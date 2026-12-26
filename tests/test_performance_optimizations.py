import json
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium import spaces

from smg_rl import dqn_training
from smg_rl.async_collector import AsyncSubprocCollector
from smg_rl.config import load_config
from smg_rl.distributional import random_shift
from smg_rl.dqn import DistributionalAgent
from smg_rl.dqn_replay import PrioritizedFrames
from smg_rl.replay import replay_signature


class VariableDelayEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, delay, worker_id):
        self.delay = delay
        self.worker_id = worker_id
        self.steps = 0
        self.episode = 0
        self.observation_space = spaces.Dict({
            'image': spaces.Box(0, 255, (4, 40, 40), np.uint8),
            'scenario': spaces.Box(0, 1, (1,), np.float32),
        })
        self.action_space = spaces.Discrete(8)

    def _obs(self):
        value = (self.worker_id * 50 + self.episode * 10 + self.steps) % 256
        return {
            'image': np.full((4, 40, 40), value, np.uint8),
            'scenario': np.ones(1, np.float32),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode += 1
        self.steps = 0
        return self._obs(), {'start_kind': 'full_start'}

    def step(self, action):
        if self.delay:
            time.sleep(self.delay)
        self.steps += 1
        done = self.steps == 3
        info = {
            'worker_episode': self.episode,
            'episode_step': self.steps,
            'variation': 'sweet_sweet',
            'start_kind': 'full_start',
            'dead': done,
            'complete': False,
            'scene_nerve': 0x806A1BD0,
            'health_lost': 0,
            'start_relative_route_progress': 0.01 * self.steps,
        }
        if done:
            info['episode'] = {'r': -1.0, 'l': self.steps}
        return self._obs(), float(action) * 0.01, done, False, info


@dataclass
class VariableDelayFactory:
    delay: float
    worker_id: int

    def __call__(self):
        return VariableDelayEnv(self.delay, self.worker_id)


def test_random_shift_preserves_shape_dtype_and_pads_replicated_borders():
    torch.manual_seed(0)
    images = torch.arange(2 * 4 * 16 * 16, dtype=torch.uint8).reshape(2, 4, 16, 16)
    assert torch.equal(random_shift(images, 0), images)
    shifted = random_shift(images, 4)
    assert shifted.shape == images.shape
    assert shifted.dtype == images.dtype
    assert not torch.equal(shifted, images)
    constant = torch.full((2, 4, 16, 16), 77, dtype=torch.uint8)
    assert torch.equal(random_shift(constant, 4), constant)


def test_agent_random_shift_validation_and_munchausen_update():
    sig = {'image_size': 40, 'scenario_names': ['fixture'], 'action_names': list('01234567')}
    base = {
        'algorithm': 'iqn', 'frame_stack': 4, 'hidden': 32, 'channels': 2,
        'quantiles': 4, 'cosine_embedding': 8, 'learning_rate': 1e-3,
        'learning_starts': 1, 'epsilon': 0.0, 'beta_start': 0.4, 'beta_steps': 1000,
        'batch_size': 4, 'max_grad_norm': 10.0, 'priority_epsilon': 1e-6,
        'target_update_interval': 1, 'weight_decay': 0.01, 'target_soft_tau': 0.05,
        'munchausen': {'alpha': 0.9, 'tau': 0.03, 'floor': -1.0},
        'random_shift_pad': 4,
    }
    agent = DistributionalAgent(sig, base, device='cpu', seed=7)
    replay = PrioritizedFrames(16, 40, n_step=1, gamma=0.99, seed=7)
    for value in range(6):
        start = replay.add_frame(np.full((40, 40), value * 10, np.uint8))
        end = replay.add_frame(np.full((40, 40), value * 10 + 1, np.uint8), start)
        replay.append(0, start, value % 8, 0.1, end, 0, False, True)
    metrics = agent.update(replay)
    assert np.isfinite(metrics['loss']) and 'munchausen_bonus' in metrics
    assert agent.updates == 1 and agent.target_updates == 1
    with pytest.raises(ValueError, match='random_shift_pad'):
        DistributionalAgent(sig, {**base, 'random_shift_pad': -1}, device='cpu')
    with pytest.raises(ValueError, match='random_shift_pad'):
        DistributionalAgent(sig, {**base, 'random_shift_pad': 10}, device='cpu')


def test_async_collector_does_not_stall_fast_worker_behind_slow_sibling():
    collector = AsyncSubprocCollector([VariableDelayFactory(0.25, 0), VariableDelayFactory(0.0, 1)], timeout=30.0)
    try:
        collector.seed(13)
        observations, reset_infos = collector.reset()
        assert len(observations) == 2 and len(reset_infos) == 2
        collector.step_worker_async(0, 0)
        collector.step_worker_async(1, 1)
        counts = [0, 0]
        while counts[0] == 0:
            ready = collector.wait_ready()
            for index, _, _, _, _, _ in ready:
                counts[index] += 1
                if counts[0] == 0:
                    collector.step_worker_async(index, index)
        # Worker 1 must complete multiple steps while worker 0 finishes its single 250 ms step.
        assert counts[1] >= 3
        snapshot = collector.timing_snapshot()
        assert snapshot['step_counts'][1] >= 3
    finally:
        collector.close()
        assert all(not process.is_alive() for process in collector.processes)


def test_train_dqn_async_collection_and_high_utd_reconcile_replay_and_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(dqn_training, 'require_memory_headroom', lambda: None)
    monkeypatch.setattr(dqn_training, 'memory_snapshot', lambda: {
        'commit_available_bytes': 16 * 2**30, 'physical_available_bytes': 8 * 2**30})
    monkeypatch.setattr(dqn_training, 'require_disk_headroom', lambda _: None)
    monkeypatch.setattr(dqn_training, 'disk_snapshot', lambda _: {'runs': {'free_bytes': 8 * 2**30}})

    config = load_config('config/iqn-smg1.yaml')
    config['paths'].update(runs=str(tmp_path / 'runs'), tensorboard=str(tmp_path / 'tensorboard'))
    config['environment']['image_size'] = 40
    config['parallel'].update(workers=2, async_collection=True)
    config['training']['device'] = 'cpu'
    config['dqn'].update(
        capacity=64, learning_starts=2, batch_size=2, channels=2, hidden=32,
        train_every=2, updates_per_step=2, target_update_interval=2, quantiles=4,
        random_shift_pad=4,
    )
    monkeypatch.setattr(
        dqn_training, 'LeanWorkerFactory',
        lambda cfg, idx, run_dir: VariableDelayFactory(0.03 if idx == 0 else 0.0, idx),
    )
    run = dqn_training.train_dqn(config, 10)
    status = json.loads((run / 'status.json').read_text(encoding='utf-8'))
    assert status['state'] == 'completed'
    assert status['real_decisions'] == 10
    assert status['replay_emitted'] == 10
    # 10 decisions with train_every=2, learning_starts=2 and updates_per_step=2 yields >= 6 updates.
    assert status['optimizer_updates'] >= 6
    agent, replay = DistributionalAgent.load(
        run / 'checkpoint-final', replay_signature(config), config['dqn'],
        {'capacity': 64, 'image_size': 40, 'stack': 4, 'workers': 2, 'n_step': 3, 'gamma': 0.997, 'alpha': 0.5},
    )
    assert agent.real_decisions == replay.emitted == 10
    assert not any(replay.pending)
