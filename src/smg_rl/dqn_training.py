"""Finite real-pixel Rainbow/IQN collection, optimization and TensorBoard logging."""

import json
import os
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.utils.tensorboard import SummaryWriter

from smg_rl.actions import action_set
from smg_rl.async_collector import AsyncSubprocCollector
from smg_rl.curriculum import BackwardCurriculum
from smg_rl.diagnostics import StageProfiler, atomic_json
from smg_rl.dqn import DistributionalAgent
from smg_rl.dqn_replay import PrioritizedFrames
from smg_rl.lean_worker import LeanWorkerFactory
from smg_rl.parallel import runtime_directory
from smg_rl.profiles import PROFILES, game_id, require_training_enabled
from smg_rl.replay import replay_signature
from smg_rl.resource_disk import disk_safe, disk_snapshot, require_disk_headroom
from smg_rl.resource_memory import memory_safe, memory_snapshot, require_memory_headroom
from smg_rl.train import new_run
from smg_rl.vector import MeasuredSubprocVecEnv


def prepare_dqn(config, resume=None):
    require_training_enabled(config)
    if 'world_model' in config or config.get('novelty', {}).get('enabled', True):
        raise ValueError('Model-free profiles must omit world_model and explicitly disable visual curiosity.')
    s = config['dqn']
    integers = ('capacity', 'n_step', 'batch_size', 'learning_starts', 'train_every',
                'target_update_interval', 'quantiles', 'beta_steps', 'frame_stack')
    if any(type(s[k]) is not int or s[k] < 1 for k in integers):
        raise ValueError('DQN budgets/dimensions must be positive integers.')
    values = [s[k] for k in ('gamma', 'alpha', 'beta_start', 'epsilon', 'learning_rate', 'max_grad_norm', 'priority_epsilon')]
    if (not np.isfinite(values).all() or not 0 < s['gamma'] <= 1 or not 0 <= s['alpha'] <= 1
            or not 0 <= s['beta_start'] <= 1 or not 0 <= s['epsilon'] <= 1
            or min(s['learning_rate'], s['max_grad_norm'], s['priority_epsilon']) <= 0
            or s['capacity'] < s['learning_starts'] or s['frame_stack'] != config['environment']['frame_stack']
            or len(action_set(config)) != 8 or config['parallel']['frame_skip'] != 12):
        raise ValueError('Invalid model-free replay/learning settings.')
    if ('updates_per_step' in s and (type(s['updates_per_step']) is not int or s['updates_per_step'] < 1)):
        raise ValueError('updates_per_step must be a positive integer.')
    if ('epsilon_decay_decisions' in s and (type(s['epsilon_decay_decisions']) is not int
            or s['epsilon_decay_decisions'] < 1 or not np.isfinite(s.get('epsilon_start', 1.))
            or not s['epsilon'] <= s.get('epsilon_start', 1.) <= 1)):
        raise ValueError('Invalid real-decision exploration schedule.')
    parameters = {'capacity': s['capacity'], 'image_size': config['environment']['image_size'],
        'stack': s['frame_stack'], 'workers': config['parallel']['workers'],
        'n_step': s['n_step'], 'gamma': s['gamma'], 'alpha': s['alpha']}
    estimated = (2 * s['capacity'] + 2 * parameters['workers'] * (s['n_step'] + s['frame_stack']) + 16) * parameters['image_size'] ** 2
    if estimated > s['max_replay_bytes'] or estimated > .4 * psutil.virtual_memory().available:
        raise MemoryError('Configured frame replay exceeds its memory budget/current RAM headroom.')
    torch.set_num_threads(config['training']['torch_threads'])
    signature = replay_signature(config)
    amp = bool(config['training'].get('amp', False))
    if resume:
        return DistributionalAgent.load(resume, signature, s, parameters, config['training']['device'], amp=amp)
    return (DistributionalAgent(signature, s, config['training']['device'], config['training']['seed'], amp=amp),
            PrioritizedFrames(**parameters, seed=config['training']['seed']))


def demonstration_schedule(config):
    """Optional scripted assisted episodes that replay a verified action sequence from one anchor.

    Their transitions are real emulator experience, but their outcomes are scripted fixtures:
    never learned success, never curriculum evidence."""
    settings = config.get('demonstration')
    if not settings:
        return None
    # Either one anchor/actions pair or a mapping of verified anchor files to action sequences.
    sequences = settings.get('sequences') or {settings.get('anchor'): settings.get('actions')}
    every = settings.get('every_episodes')
    if (not config.get('curriculum', {}).get('enabled') or type(every) is not int or every < 2
            or any(not isinstance(anchor, str) or not actions
                   or any(type(a) is not int or not 0 <= a < len(action_set(config)) for a in actions)
                   for anchor, actions in sequences.items())):
        raise ValueError('A demonstration needs an assisted anchor, valid actions and a sparse episode interval.')
    margin = settings.get('margin')
    if margin is not None and (not np.isfinite(margin) or margin <= 0):
        raise ValueError('A demonstration margin must be positive and finite.')
    # 'uniform_prefix' replays a random-length prefix and hands over to the policy (backward from demonstration).
    handover = settings.get('handover', 'full')
    if handover not in ('full', 'uniform_prefix'):
        raise ValueError('A demonstration handover is either full or uniform_prefix.')
    # Optional extra verified sequences per anchor that rejoin the goal after a deviation from the main one.
    recoveries = settings.get('recovery_sequences') or {}
    if any(anchor not in sequences or not isinstance(extra, list) or not extra
           or any(not actions or any(type(a) is not int or not 0 <= a < len(action_set(config)) for a in actions)
                  for actions in extra) for anchor, extra in recoveries.items()):
        raise ValueError('Recovery sequences need a main sequence per anchor and valid actions.')
    return {'sequences': sequences, 'every_episodes': every, 'margin': margin, 'handover': handover,
            'recoveries': recoveries}


def demonstration_key(reset_info):
    """Sequence key of a start: its anchor file, or 'full_start' for the canonical start."""
    return reset_info.get('anchor_id') or ('full_start' if reset_info.get('start_kind') == 'full_start' else None)


def deadline_timestamp(value):
    if value is None:
        return None
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError('An absolute deadline must include its timezone.')
    return parsed.timestamp()


def train_dqn(config, steps, resume=None, max_seconds=None, deadline_utc=None):
    config = deepcopy(config)
    workers = config['parallel']['workers']
    physical_reserve = config.get('resource_guard', {}).get('physical_reserve_bytes', 512 * 2**20)
    # Validate before any worker is started; existing profiles retain their guard.
    memory_safe(memory_snapshot(), physical_reserve_bytes=physical_reserve)
    if steps < 1 or steps % workers:
        raise ValueError('Use a finite real-decision budget divisible by the worker count.')
    if max_seconds is not None and (not np.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError('The optional wall-clock budget must be positive and finite.')
    deadline = deadline_timestamp(deadline_utc)
    if deadline is not None and deadline <= time.time():
        raise ValueError('The absolute collection deadline has already passed.')
    require_disk_headroom(config)
    agent, replay = prepare_dqn(config, resume)
    demonstration = demonstration_schedule(config)
    backward = None
    if config.get('curriculum', {}).get('mode') == 'human_backward_v2' and config['curriculum']['enabled']:
        backward = BackwardCurriculum(config['paths']['curriculum'], config['curriculum']['spec_sha256'],
                                      config['paths']['curriculum_progress'], config.get('frontier_rule'))
    config['model_free_run'] = 'online'
    run = new_run(config, 'dqn')
    atomic_json(run / 'controller.json', {'pid': os.getpid(), 'created_time': psutil.Process().create_time(),
        'workers': workers, 'algorithm': agent.settings['algorithm'], 'resume': str(resume) if resume else None,
        'requested_additional': steps, 'source_count': agent.real_decisions, 'target_count': agent.real_decisions + steps,
        'max_seconds': max_seconds, 'deadline_utc': deadline_utc})
    print(json.dumps({'run': str(run)}), flush=True)
    config['paths']['user'] = str(runtime_directory(config, run) / 'template')
    started, initial = time.perf_counter(), agent.real_decisions
    start_updates = agent.updates
    state, error, vector = 'running', None, None
    metrics, infos, actions_metrics = {}, (), {}
    counts = np.zeros(len(action_set(config)), np.int64)
    profiler = StageProfiler()
    logdir = Path(config['paths']['tensorboard']) / agent.settings['algorithm'] / game_id(config) / run.name
    writer = SummaryWriter(str(logdir), flush_secs=10)
    ledger = (run / 'collector-steps.jsonl').open('x', encoding='utf-8')
    attempts_ledger = (run / 'attempts.jsonl').open('x', encoding='utf-8')
    writer.add_text('configuration', json.dumps(config, indent=2))
    writer.add_text('accounting', 'Only real emulator decisions; no world model, synthetic rollouts or imagined transitions.')
    full_stars, assisted_stars, deaths, damage, episode_counts = 0, 0, 0, 0, 0
    scripted_stars, scripted_episodes = 0, 0
    scripted, script_step, worker_starts = [False] * workers, [0] * workers, [0] * workers
    script_anchor, script_length = [None] * workers, [0] * workers
    script_sequence = [None] * workers
    probe, frontier_starts, probe_stars, probe_episodes = [False] * workers, 0, 0, 0
    handover_rng = np.random.default_rng(config['training']['seed'] + 7919)
    # Optional collection-only epsilon: the signed agent settings (and thus resume) stay unchanged.
    exploration = config.get('exploration', {}).get('epsilon')
    if exploration is not None and not (np.isfinite(exploration) and 0 <= exploration <= 1):
        raise ValueError('The collection epsilon must be finite and between zero and one.')

    def schedule(index, reset_info):
        nonlocal frontier_starts
        # Every Nth anchor start per worker replays the demonstration; the rest are policy-driven.
        worker_starts[index] += 1
        # With start jitter, open-loop demonstrations run only from exact (unjittered) anchor states.
        exact = (reset_info.get('start_jitter_frames', 0) == 0 if config['environment'].get('assisted_start_jitter_frames')
                 else worker_starts[index] % demonstration['every_episodes'] == 1) if demonstration else False
        scripted[index] = bool(demonstration and demonstration_key(reset_info) in demonstration['sequences'] and exact)
        script_anchor[index] = demonstration_key(reset_info)
        script_step[index] = 0
        # Under the hybrid rule every Nth policy start at the frontier acts greedily (epsilon 0).
        probe[index] = False
        if (backward is not None and backward.rule and not scripted[index]
                and reset_info.get('start_kind') == 'curriculum' and script_anchor[index] == backward.current()):
            frontier_starts += 1
            probe[index] = frontier_starts % backward.rule['probe_every'] == 0
        if scripted[index]:
            pool = [demonstration['sequences'][script_anchor[index]],
                    *demonstration['recoveries'].get(script_anchor[index], [])]
            # Draw only when recoveries exist so runs without them keep their random stream.
            script_sequence[index] = pool[int(handover_rng.integers(len(pool)))] if len(pool) > 1 else pool[0]
            length = len(script_sequence[index])
            script_length[index] = (int(handover_rng.integers(length + 1))
                                    if demonstration['handover'] == 'uniform_prefix' else length)
    stop_reason = None
    memory_guard_snapshot = None
    visual_parameter = next(agent.online.conv.parameters())
    visual_before = visual_parameter.detach().clone()
    visual_probe = None

    def publish():
        elapsed = time.perf_counter() - started
        record = {'state': state, 'algorithm': agent.settings['algorithm'],
            'timesteps': agent.real_decisions, 'real_decisions': agent.real_decisions,
            'requested_additional': steps, 'source_count': initial, 'target_count': initial + steps,
            'optimizer_updates': agent.updates, 'target_updates': agent.target_updates,
            'imagined_transitions': 0, 'sampled_transitions': agent.updates * agent.settings['batch_size'],
            'replay_transitions': replay.size, 'replay_emitted': replay.emitted,
            'replay_bytes': replay.bytes_allocated, 'elapsed_seconds': elapsed,
            'max_seconds': max_seconds, 'stop_reason': stop_reason,
            'epsilon': agent.epsilon() if exploration is None else exploration,
            'deadline_utc': deadline_utc,
            'decisions_per_second': (agent.real_decisions - initial) / max(elapsed, 1e-6),
            'emulated_frames_per_second': 12 * (agent.real_decisions - initial) / max(elapsed, 1e-6),
            'full_start_stars_this_run': full_stars, 'assisted_stars_this_run': assisted_stars,
            'scripted_demonstration_stars_this_run': scripted_stars,
            'scripted_demonstration_episodes_this_run': scripted_episodes,
            'frontier_probe_stars_this_run': probe_stars, 'frontier_probe_episodes_this_run': probe_episodes,
            'episodes_this_run': episode_counts, 'deaths_this_run': deaths, 'nonfatal_hp_lost_this_run': damage,
            'attempts': agent.attempts,
            'completed_attempts': sum(v['completed'] for v in agent.attempts.values()),
            'tensorboard': str(logdir), 'updated_at': datetime.now(timezone.utc).isoformat(),
            'losses': metrics, 'timings': profiler.snapshot(), 'error': error,
            'memory': memory_snapshot(),
            'memory_guard_snapshot': memory_guard_snapshot,
            'disk': disk_snapshot(config),
            'visual_encoder_trainable': all(p.requires_grad for p in agent.online.conv.parameters()),
            'visual_encoder_first_update_probe': visual_probe,
            'start_kinds': [i.get('start_kind') for i in infos],
            'start_relative_route_progress': [i.get('start_relative_route_progress') for i in infos],
            'active_attempts': [{k: i.get(k) for k in ('variation', 'start_kind', 'worker_episode',
                'episode_step', 'start_relative_route_progress', 'dead', 'complete')} for i in infos],
            'note': 'Opening route/projection values are not native mission percentage. No final-policy success claim from collection maxima.'}
        atomic_json(run / 'status.json', record)
        for tag, value in {**metrics, **actions_metrics}.items():
            writer.add_scalar(f'learning/{tag}', value, agent.real_decisions)
        writer.add_scalar('learning/epsilon', agent.epsilon(), agent.real_decisions)
        for key in ('optimizer_updates', 'replay_transitions', 'replay_bytes', 'decisions_per_second',
                    'emulated_frames_per_second', 'full_start_stars_this_run', 'assisted_stars_this_run', 'deaths_this_run'):
            writer.add_scalar(f'training/{key}', record[key], agent.real_decisions)
        writer.add_scalar('resources/available_ram_gib', psutil.virtual_memory().available / 2**30, agent.real_decisions)
        writer.add_scalar('resources/commit_available_gib', record['memory']['commit_available_bytes'] / 2**30,
                          agent.real_decisions)
        for index, name in enumerate(agent.signature['action_names']):
            writer.add_scalar(f'actions/{name}', counts[index] / max(1, counts.sum()), agent.real_decisions)
        for name, item in profiler.snapshot().items():
            if isinstance(item, dict) and 'mean_ms' in item:
                writer.add_scalar(f'timing/{name}_mean_ms', item['mean_ms'], agent.real_decisions)

    try:
        require_memory_headroom()
        shape = (config['environment']['frame_stack'], config['environment']['image_size'], config['environment']['image_size'])
        async_mode = bool(config['parallel'].get('async_collection', False))
        updates_per_step = int(agent.settings.get('updates_per_step', 1))
        factories = [LeanWorkerFactory(config, i, str(run)) for i in range(workers)]

        def run_updates(count):
            nonlocal metrics, visual_probe
            for _ in range(count):
                with profiler.measure('q_update'):
                    metrics = agent.update(replay, (demonstration or {}).get('margin'))
                    if visual_probe is None:
                        visual_probe = {'weights_changed': not torch.equal(visual_before, visual_parameter.detach()),
                            'gradient_l2': float(visual_parameter.grad.norm()) if visual_parameter.grad is not None else None,
                            'source_optimizer_updates': start_updates, 'observed_optimizer_updates': agent.updates}

        def choose_actions(batch_obs, worker_indices):
            with profiler.measure('policy_inference'):
                chosen, act_metrics = agent.act(batch_obs, epsilon_override=exploration)
                probed_mask = [probe[i] for i in worker_indices]
                if any(probed_mask):
                    greedy, _ = agent.act(batch_obs, evaluate=True)
                    mask = np.asarray(probed_mask)
                    chosen[mask] = greedy[mask]
            script_flags, probe_flags, demo_flags = [], [], []
            for pos, index in enumerate(worker_indices):
                script_flags.append(scripted[index])
                probe_flags.append(probe[index])
                demo_now = False
                if scripted[index]:
                    sequence = script_sequence[index]
                    if script_step[index] < script_length[index]:
                        chosen[pos] = sequence[script_step[index]]
                        demo_now = True
                    script_step[index] += 1  # After the sequence, the policy continues the episode.
                demo_flags.append(demo_now)
            counts[:] += np.bincount(chosen, minlength=len(counts))
            return chosen, act_metrics, script_flags, probe_flags, demo_flags

        def record_transition(index, prev_obs_scenario, action, reward, done_flag, info, next_obs_item,
                              reset_info_item, script_flag, probe_flag, demo_flag):
            nonlocal full_stars, assisted_stars, deaths, damage, episode_counts
            nonlocal scripted_stars, scripted_episodes, probe_stars, probe_episodes
            terminal = bool(done_flag and not info.get('TimeLimit.truncated', False))
            successor = info['terminal_observation'] if done_flag else next_obs_item
            next_frame = replay.add_frame(successor['image'][-1], current[index])
            replay.append(index, current[index], int(action), float(reward), next_frame,
                          int(prev_obs_scenario.argmax()), terminal, bool(done_flag), assisted[index], demo_flag)
            current[index] = (replay.add_frame(next_obs_item['image'][-1]) if done_flag else next_frame)
            damage += int(info.get('health_lost', 0)) if not info.get('dead') and not info.get('complete') else 0
            if done_flag:
                name, kind = info['variation'], info['start_kind']
                star = info.get('complete') and not info.get('dead') and info['scene_nerve'] in PROFILES[game_id(config)].complete
                if script_flag:
                    kind = 'scripted_demonstration'
                    scripted_stars += int(bool(star))
                    scripted_episodes += 1
                elif probe_flag:
                    kind = 'frontier_probe'
                    probe_stars += int(bool(star))
                    probe_episodes += 1
                    backward.record_probe(info['frontier_state'], bool(star), agent.real_decisions)
                full_stars += int(bool(star) and kind == 'full_start')
                assisted_stars += int(bool(star) and kind in ('curriculum', 'frontier'))
                if backward is not None and kind == 'curriculum':
                    backward.record(info['frontier_state'], bool(star), agent.real_decisions)
                deaths += int(info.get('dead', False))
                episode_counts += 1
                key = f'{name}/{kind}'
                attempt = agent.attempts.setdefault(key, {'completed': 0, 'ram_stars': 0, 'deaths': 0,
                    'timeouts': 0, 'best_opening_advance': 0., 'recent_opening_advances': []})
                advance = float(info.get('start_relative_route_progress') or 0)
                attempt['completed'] += 1
                attempt['ram_stars'] += int(bool(star))
                attempt['deaths'] += int(bool(info.get('dead')))
                attempt['timeouts'] += int(not info.get('dead') and not star)
                attempt['best_opening_advance'] = max(attempt['best_opening_advance'], advance)
                attempt['recent_opening_advances'] = (attempt['recent_opening_advances'] + [advance])[-100:]
                handed = {'script_prefix': script_length[index]} if script_flag else {}
                attempts_ledger.write(json.dumps({'mission': name, 'start_kind': kind, **handed,
                    'attempt': attempt['completed'], 'worker': index, 'worker_episode': info['worker_episode'],
                    'real_decisions': agent.real_decisions, 'optimizer_updates': agent.updates,
                    'ram_star': bool(star), 'goal_reached': bool(info.get('goal_reached')), 'dead': bool(info.get('dead')),
                    'opening_advance': advance, 'purple_coins_best': info.get('purple_coins_best'),
                    'return': float(info['episode']['r']), 'decisions': int(info['episode']['l'])}) + '\n')
                for metric_key, value in {'return': info['episode']['r'], 'decisions': info['episode']['l'],
                    'ram_star': bool(star), 'opening_advance': info.get('start_relative_route_progress') or 0,
                    **({'purple_coins_best': info['purple_coins_best']}
                       if info.get('purple_coins_best') is not None else {})}.items():
                    writer.add_scalar(f'episodes/{name}/{kind}/{metric_key}', value, agent.real_decisions)
                    writer.add_scalar(f'attempt_axis/{name}/{kind}/{metric_key}', value, attempt['completed'])
                writer.add_scalar(f'attempt_axis/{name}/{kind}/mean_opening_last100',
                    np.mean(attempt['recent_opening_advances']), attempt['completed'])
                assisted[index] = reset_info_item.get('start_kind') in ('curriculum', 'frontier')
                schedule(index, reset_info_item)

        if async_mode:
            vector = AsyncSubprocCollector(factories, timeout=config['parallel']['worker_timeout'])
            vector.seed(config['training']['seed'] + agent.real_decisions)
            obs_list, reset_infos = vector.reset()
            current = [replay.add_frame(obs['image'][-1]) for obs in obs_list]
            assisted = [info.get('start_kind') in ('curriculum', 'frontier') for info in reset_infos]
            for index in range(workers):
                schedule(index, reset_infos[index])
            infos = [{} for _ in range(workers)]
            publish()
            # Dispatch initial actions for all workers without waiting on a shared barrier.
            init_batch = {'image': np.stack([o['image'] for o in obs_list]),
                          'scenario': np.stack([o['scenario'] for o in obs_list])}
            init_actions, actions_metrics, init_script, init_probe, init_demo = choose_actions(
                init_batch, list(range(workers)))
            in_flight_meta = {}
            for index in range(workers):
                in_flight_meta[index] = (agent.updates, int(init_actions[index]), obs_list[index]['scenario'],
                                         init_script[index], init_probe[index], init_demo[index])
                vector.step_worker_async(index, int(init_actions[index]))
            tick = 0
            while agent.real_decisions < initial + steps and not (run / 'STOP').exists():
                if deadline is not None and time.time() >= deadline:
                    stop_reason = 'scheduled_deadline'
                    break
                if max_seconds is not None and time.perf_counter() - started >= max_seconds:
                    stop_reason = 'wall_clock_budget'
                    break
                with profiler.measure('emulator_collection'):
                    ready_items = vector.wait_ready()
                # Process up to remaining decision budget cleanly.
                remaining_budget = initial + steps - agent.real_decisions
                if len(ready_items) > remaining_budget:
                    ready_items = ready_items[:remaining_budget]
                ready_indices = [item[0] for item in ready_items]
                before_decisions = agent.real_decisions
                agent.real_decisions += len(ready_items)
                # Record transitions and update per-worker state first so schedules reflect resets.
                ledger_actions, ledger_episodes, ledger_steps = [], [], []
                ledger_script, ledger_probe, ledger_demo, ledger_updates = [], [], [], []
                for index, next_obs_item, reward, done_flag, info, reset_info_item in ready_items:
                    pol_upd, act, prev_scen, s_flag, p_flag, d_flag = in_flight_meta.pop(index)
                    infos[index] = info
                    obs_list[index] = next_obs_item
                    record_transition(index, prev_scen, act, reward, done_flag, info, next_obs_item,
                                      reset_info_item, s_flag, p_flag, d_flag)
                    ledger_actions.append(act)
                    ledger_episodes.append(info['worker_episode'])
                    ledger_steps.append(info['episode_step'])
                    ledger_script.append(s_flag)
                    ledger_probe.append(p_flag)
                    ledger_demo.append(d_flag)
                    ledger_updates.append(pol_upd)
                ledger.write(json.dumps({'real_before_action': before_decisions,
                    'workers': ready_indices, 'policy_optimizer_updates': ledger_updates,
                    'actions': ledger_actions, 'worker_episodes': ledger_episodes,
                    'episode_steps': ledger_steps, 'scripted': ledger_script,
                    'probed': ledger_probe, 'demonstrated': ledger_demo}) + '\n')
                # Re-dispatch ready workers immediately so emulators run while learner updates.
                if agent.real_decisions < initial + steps and not (run / 'STOP').exists():
                    next_batch = {'image': np.stack([obs_list[i]['image'] for i in ready_indices]),
                                  'scenario': np.stack([obs_list[i]['scenario'] for i in ready_indices])}
                    next_actions, actions_metrics, n_script, n_probe, n_demo = choose_actions(
                        next_batch, ready_indices)
                    for pos, index in enumerate(ready_indices):
                        in_flight_meta[index] = (agent.updates, int(next_actions[pos]), obs_list[index]['scenario'],
                                                 n_script[pos], n_probe[pos], n_demo[pos])
                        vector.step_worker_async(index, int(next_actions[pos]))
                due = ((agent.real_decisions // agent.settings['train_every']
                        - before_decisions // agent.settings['train_every']) * updates_per_step)
                if replay.size >= agent.settings['learning_starts'] and due > 0:
                    run_updates(due)
                tick += 1
                if tick % 64 == 0:
                    assert all(np.array_equal(replay.observation(current[i]), obs_list[i]['image']) for i in range(workers))
                    writer.add_image('observations/actual_four_frame_stack', np.concatenate(obs_list[0]['image'], axis=1),
                                     agent.real_decisions, dataformats='HW')
                    publish()
                    ledger.flush()
                    attempts_ledger.flush()
                    memory_guard_snapshot = memory_snapshot()
                    if not memory_safe(memory_guard_snapshot, physical_reserve_bytes=physical_reserve):
                        stop_reason = 'memory_pressure'
                        break
                    if not disk_safe(disk_snapshot(config)):
                        stop_reason = 'disk_pressure'
                        break
        else:
            vector = MeasuredSubprocVecEnv(factories, shape, shared=False, receive_order='ordered',
                                           timeout=config['parallel']['worker_timeout'], lean=True)
            vector.seed(config['training']['seed'] + agent.real_decisions)
            observation = vector.reset()
            current = [replay.add_frame(image[-1]) for image in observation['image']]
            assisted = [i.get('start_kind') in ('curriculum', 'frontier') for i in vector.reset_infos]
            for index in range(workers):
                schedule(index, vector.reset_infos[index])
            tick, deferred = 0, 0
            # Optional actor/learner overlap: updates owed by the previous tick run while emulators step.
            overlap = config['parallel'].get('overlap_learning', False)
            publish()
            while agent.real_decisions < initial + steps and not (run / 'STOP').exists():
                if deadline is not None and time.time() >= deadline:
                    stop_reason = 'scheduled_deadline'
                    break
                if max_seconds is not None and time.perf_counter() - started >= max_seconds:
                    stop_reason = 'wall_clock_budget'
                    break
                policy_updates = agent.updates
                actions, actions_metrics, script, probed, demonstrated = choose_actions(
                    observation, list(range(workers)))
                if overlap:
                    vector.step_async(actions)
                    run_updates(deferred)
                    deferred = 0
                    with profiler.measure('emulator_collection'):
                        next_observation, rewards, done, infos = vector.step_wait()
                else:
                    with profiler.measure('emulator_collection'):
                        next_observation, rewards, done, infos = vector.step(actions)
                agent.real_decisions += workers
                ledger.write(json.dumps({'real_before_action': agent.real_decisions - workers,
                    'policy_optimizer_updates': policy_updates, 'actions': actions.tolist(),
                    'worker_episodes': [i['worker_episode'] for i in infos],
                    'episode_steps': [i['episode_step'] for i in infos], 'scripted': script, 'probed': probed,
                    'demonstrated': demonstrated}) + '\n')
                for index in range(workers):
                    next_obs_item = {k: v[index] for k, v in next_observation.items()}
                    record_transition(index, observation['scenario'][index], int(actions[index]),
                                      float(rewards[index]), bool(done[index]), infos[index], next_obs_item,
                                      vector.reset_infos[index], script[index], probed[index], demonstrated[index])
                observation = next_observation
                # Real-decision interval, independent of vector width.
                due = ((agent.real_decisions // agent.settings['train_every']
                        - (agent.real_decisions - workers) // agent.settings['train_every']) * updates_per_step)
                if replay.size >= agent.settings['learning_starts']:
                    if overlap:
                        deferred = due
                    else:
                        run_updates(due)
                tick += 1
                if tick % 64 == 0:
                    assert all(np.array_equal(replay.observation(current[i]), observation['image'][i]) for i in range(workers))
                    writer.add_image('observations/actual_four_frame_stack', np.concatenate(observation['image'][0], axis=1),
                                     agent.real_decisions, dataformats='HW')
                    publish()
                    ledger.flush()
                    attempts_ledger.flush()
                    memory_guard_snapshot = memory_snapshot()
                    if not memory_safe(memory_guard_snapshot, physical_reserve_bytes=physical_reserve):
                        stop_reason = 'memory_pressure'
                        break
                    if not disk_safe(disk_snapshot(config)):
                        stop_reason = 'disk_pressure'
                        break
        state = 'stopped' if (run / 'STOP').exists() or stop_reason in ('memory_pressure', 'disk_pressure') else 'completed'
        stop_reason = stop_reason or ('owner_stop' if state == 'stopped' else 'decision_budget')
    except KeyboardInterrupt:
        state = 'stopped'
        stop_reason = 'interrupted'
    except BaseException as exc:
        state, error = 'failed', repr(exc)
        (run / 'error.txt').write_text(error, encoding='utf-8')
        raise
    finally:
        try:
            if vector is not None:
                vector.close()
            replay.flush_cuts()
            with profiler.measure('checkpoint'):
                agent.save(run / 'checkpoint-final', replay)
            assert replay.emitted == agent.real_decisions
            atomic_json(run / 'block-summary.json', {'source_real': initial, 'final_real': agent.real_decisions,
                'new_real': agent.real_decisions - initial, 'new_optimizer_updates': agent.updates - start_updates,
                'state': state, 'checkpoint': str(run / 'checkpoint-final'), 'imagined_transitions': 0,
                'stop_reason': stop_reason, 'max_seconds': max_seconds, 'deadline_utc': deadline_utc})
            publish()
        except BaseException as checkpoint_error:
            state, stop_reason = 'failed', 'checkpoint_failure'
            error = f'{error or "Collection finalization"}; checkpoint/close error: {checkpoint_error!r}'
            # A failed checkpoint must not leave a healthy-looking running status.
            # Publication can still fail on a completely exhausted volume.
            publish()
            raise
        finally:
            writer.flush()
            writer.close()
            ledger.close()
            attempts_ledger.close()
    return run
