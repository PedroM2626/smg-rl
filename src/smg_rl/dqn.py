"""Model-free distributional Q-learning and immutable resumable checkpoints."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from smg_rl.checkpoints import digest
from smg_rl.diagnostics import atomic_json
from smg_rl.distributional import (
    DistributionalQ,
    categorical_projection,
    munchausen_terms,
    quantile_huber,
    random_shift,
)
from smg_rl.dqn_replay import PrioritizedFrames


class DistributionalAgent:
    def __init__(self, signature, settings, device='cpu', seed=42, amp=False):
        self.signature, self.settings, self.device = signature, settings, torch.device(device)
        self.amp = bool(amp) and self.device.type == 'cuda'
        if self.device.type == 'cuda':
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(seed)
        self.online = DistributionalQ(signature, settings).to(self.device)
        self.target = deepcopy(self.online).requires_grad_(False)
        self._online_params = tuple(self.online.parameters())
        self._target_params = tuple(self.target.parameters())
        self._rows_cache = {}
        decay = settings.get('weight_decay')
        optimizer = torch.optim.Adam if decay is None else torch.optim.AdamW
        extra = {} if decay is None else {'weight_decay': float(decay)}
        if self.device.type == 'cuda':
            extra['fused'] = True
        self.optimizer = optimizer(self.online.parameters(), lr=settings['learning_rate'],
                                   eps=settings.get('adam_epsilon', .00015), **extra)
        shift_pad = settings.get('random_shift_pad', 0)
        if type(shift_pad) is not int or not 0 <= shift_pad < signature['image_size'] // 4:
            raise ValueError('random_shift_pad must be a non-negative integer smaller than a quarter of image_size.')
        self.random_shift_pad = shift_pad
        munchausen = settings.get('munchausen')
        if munchausen is not None and settings['algorithm'] != 'iqn':
            raise ValueError('The Munchausen bonus is implemented for the iqn algorithm only.')
        if munchausen is not None and not (munchausen['tau'] > 0 and munchausen['floor'] < 0
                                           and 0 <= munchausen['alpha'] <= 1):
            raise ValueError('Munchausen needs tau > 0, floor < 0 and alpha in [0, 1].')
        soft = settings.get('target_soft_tau')
        if soft is not None and not 0 < soft <= 1:
            raise ValueError('The soft target coefficient must be in (0, 1].')
        resets = settings.get('reset')
        if resets is not None and not (type(resets.get('interval')) is int and resets['interval'] > 0
                                       and 0 <= resets.get('shrink', -1) <= 1):
            raise ValueError('Periodic resets need a positive integer interval and a shrink in [0, 1].')
        self.real_decisions, self.updates, self.target_updates = 0, 0, 0
        self.rng = np.random.default_rng(seed)
        self.attempts = {}

    def epsilon(self, evaluate=False):
        if evaluate:
            return self.settings.get('evaluation_epsilon', 0.)
        if self.real_decisions < self.settings['learning_starts']:
            return 1.
        duration = self.settings.get('epsilon_decay_decisions', 0)
        if not duration:
            return self.settings['epsilon']
        fraction = min(1., (self.real_decisions - self.settings['learning_starts']) / duration)
        start = self.settings.get('epsilon_start', 1.)
        return start + fraction * (self.settings['epsilon'] - start)

    def _rows(self, length):
        rows = self._rows_cache.get(length)
        if rows is None:
            rows = torch.arange(length, device=self.device)
            self._rows_cache[length] = rows
        return rows

    def _to_device(self, array):
        tensor = torch.from_numpy(np.ascontiguousarray(array))
        if self.device.type == 'cuda':
            return tensor.pin_memory().to(self.device, non_blocking=True)
        return tensor.to(self.device)

    @torch.no_grad()
    def act(self, observation, evaluate=False, return_values=False, epsilon_override=None):
        images = torch.as_tensor(observation['image'], device=self.device)
        scenario = torch.as_tensor(observation['scenario'], device=self.device)
        self.online.train(not evaluate)
        if not evaluate:
            self.online.reset_noise()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.amp):
            values = self.online.expected(images, scenario, self.settings['quantiles'], deterministic=evaluate)
        values_fp32 = values.float()
        actions = values_fp32.argmax(-1).cpu().numpy()
        epsilon = self.epsilon(evaluate) if epsilon_override is None else float(epsilon_override)
        if not np.isfinite(epsilon) or not 0 <= epsilon <= 1:
            raise ValueError('Evaluation epsilon must be finite and between zero and one.')
        random = self.rng.random(len(actions)) < epsilon
        actions[random] = self.rng.integers(len(self.signature['action_names']), size=int(random.sum()))
        stats = torch.stack((values_fp32.mean(), values_fp32.max())).cpu().tolist()
        metrics = {'q_mean': stats[0], 'q_max': stats[1], 'epsilon': epsilon}
        if return_values:
            metrics['q_values'] = values_fp32.cpu().numpy()
            metrics['epsilon_random_mask'] = random.copy()
        return actions, metrics

    def update(self, replay, demonstration_margin=None):
        settings = self.settings
        beta = min(1., settings['beta_start'] + (1 - settings['beta_start']) *
                   self.real_decisions / settings['beta_steps'])
        batch = replay.sample(settings['batch_size'], beta)
        arrays = {k: self._to_device(v) for k, v in batch.items() if k != 'indices'}
        scenario = torch.nn.functional.one_hot(arrays['scenario'], len(self.signature['scenario_names'])).float()
        images, successor = arrays['images'], arrays['next_images']
        if self.random_shift_pad > 0:
            images = random_shift(images, self.random_shift_pad)
            successor = random_shift(successor, self.random_shift_pad)
        actions, rewards, discounts = arrays['action'], arrays['reward'], arrays['discount']
        batch_len = len(images)
        rows = self._rows(batch_len)
        self.online.train()
        self.target.train()  # Independent factorized noise; target parameters have no gradients.
        self.online.reset_noise()
        self.target.reset_noise()
        metrics = {}
        scalar_tensors = {}
        if settings['algorithm'] == 'rainbow':
            with torch.no_grad():
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.amp):
                    selected = self.online.expected(successor, scenario).float().argmax(-1)  # Double selection.
                    distribution = self.target(successor, scenario).float().softmax(-1)[rows, selected]
                target = categorical_projection(distribution, rewards, discounts, self.online.support)
                unbounded = rewards[:, None] + discounts[:, None] * self.online.support
                scalar_tensors['support_clipped_mass'] = (distribution * (
                    (unbounded < self.online.support[0]) | (unbounded > self.online.support[-1]))).sum(-1).mean()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.amp):
                predicted = self.online(images, scenario).float().log_softmax(-1)[rows, actions]
            per_sample = -(target * predicted).sum(-1)
            priority = (target * (target.clamp_min(1e-8).log() - predicted.detach())).sum(-1).clamp_min(0)
        else:
            count = settings['quantiles']
            munchausen = settings.get('munchausen')
            with torch.no_grad():
                if munchausen is None:
                    target_taus = torch.rand(batch_len, count, device=self.device)
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.amp):
                        next_values = self.target(successor, scenario, target_taus).float()
                        selected = self.online.expected(successor, scenario, count).float().argmax(-1)
                    next_values = next_values.gather(-1, selected[:, None, None].expand(-1, count, 1)).squeeze(-1)
                    target = rewards[:, None] + discounts[:, None] * next_values
                else:
                    # Single batched target forward pass for both current and successor observations.
                    both_images = torch.cat((images, successor), dim=0)
                    both_scenario = torch.cat((scenario, scenario), dim=0)
                    both_taus = torch.rand(2 * batch_len, count, device=self.device)
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.amp):
                        both_values = self.target(both_images, both_scenario, both_taus).float()
                    current_values, next_values = both_values.chunk(2, dim=0)
                    bonus, soft = munchausen_terms(current_values.mean(1), next_values, actions,
                                                   munchausen['alpha'], munchausen['tau'], munchausen['floor'])
                    target = (rewards + bonus)[:, None] + discounts[:, None] * soft
                    scalar_tensors['munchausen_bonus'] = bonus.mean()
            taus = torch.rand(batch_len, count, device=self.device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.amp):
                predicted = self.online(images, scenario, taus).float().gather(
                    -1, actions[:, None, None].expand(-1, count, 1)).squeeze(-1)
            per_sample = quantile_huber(predicted, target, taus)
            priority = (target[:, None] - predicted.detach()[:, :, None]).abs().mean((1, 2))
        loss = (per_sample * arrays['weights']).mean()
        demo = arrays.get('demonstration')
        if demonstration_margin and demo is not None and bool(demo.any()):
            # DQfD large-margin loss on scripted demonstration rows only: the demonstrated label
            # must exceed every other label by the margin. Its outcome is never success accounting.
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.amp):
                values = (self.online.expected(images, scenario).float() if settings['algorithm'] == 'rainbow'
                          else self.online.expected(images, scenario, settings['quantiles']).float())
            margins = torch.full_like(values, float(demonstration_margin))
            margins[rows, actions] = 0.
            supervised = (values + margins).max(-1).values - values[rows, actions]
            scalar_tensors['demonstration_margin_loss'] = supervised[demo].mean().detach()
            metrics['demonstration_rows'] = int(demo.sum())
            loss = loss + supervised[demo].mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.online.parameters(), settings['max_grad_norm'], error_if_nonfinite=True)
        self.optimizer.step()
        priority_np = priority.detach().cpu().numpy() + settings['priority_epsilon']
        scalar_tensors.update(
            loss=loss.detach(),
            gradient_norm=norm.detach() if isinstance(norm, torch.Tensor) else torch.tensor(float(norm), device=self.device),
            mean_priority=priority.detach().mean(),
            effective_sample_size=arrays['weights'].sum().square() / arrays['weights'].square().sum(),
        )
        scalar_keys = list(scalar_tensors)
        scalar_values = torch.stack([scalar_tensors[k].float() for k in scalar_keys]).cpu().tolist()
        for key, value in zip(scalar_keys, scalar_values):
            metrics[key] = value
        if not np.isfinite(metrics['loss']):
            raise FloatingPointError('Nonfinite distributional Q loss.')
        replay.priorities(batch['indices'], priority_np)
        self.updates += 1
        resets = settings.get('reset')
        if resets and self.updates % resets['interval'] == 0:
            self.reset_network(resets['shrink'])
            metrics['network_reset'] = 1
        soft_tau = settings.get('target_soft_tau')
        if soft_tau is not None:
            with torch.no_grad():
                torch._foreach_lerp_(self._target_params, self._online_params, float(soft_tau))
            self.target_updates += 1
        elif self.updates % settings['target_update_interval'] == 0:
            self.target.load_state_dict(self.online.state_dict())
            self.target_updates += 1
        metrics['beta'] = beta
        return metrics

    @torch.no_grad()
    def reset_network(self, shrink):
        """Shrink-and-perturb the convolutional encoder toward a fresh random one and fully
        re-initialise every later layer; optimizer state is cleared and the target copied."""
        fresh = DistributionalQ(self.signature, self.settings).to(self.device)
        for (name, parameter), (_, random) in zip(self.online.named_parameters(), fresh.named_parameters()):
            if name.startswith('conv.'):
                parameter.mul_(1. - shrink).add_(random, alpha=shrink)
            else:
                parameter.copy_(random)
        self.optimizer.state.clear()
        self.target.load_state_dict(self.online.state_dict())

    def save(self, folder, replay):
        if replay.emitted != self.real_decisions or any(replay.pending):
            raise ValueError('Flush pending cuts and reconcile real/replay counters before checkpointing.')
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        marker = folder / '.incomplete'
        marker.touch()
        torch.save({'online': self.online.state_dict(), 'target': self.target.state_dict(),
            'optimizer': self.optimizer.state_dict(), 'real_decisions': self.real_decisions,
            'updates': self.updates, 'target_updates': self.target_updates,
            'torch_rng': torch.get_rng_state(), 'rng': self.rng.bit_generator.state, 'attempts': self.attempts,
            'cuda_rng': torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else []}, folder / 'agent.pt')
        replay.save(folder / 'replay.npz')
        atomic_json(folder / 'manifest.json', {'schema': 1, 'algorithm': self.settings['algorithm'],
            'signature': self.signature, 'settings': self.settings,
            'agent_sha256': digest(folder / 'agent.pt'), 'replay_sha256': digest(folder / 'replay.npz'),
            'replay_emitted': replay.emitted, 'real_decisions': self.real_decisions,
            'note': 'New run resumes with canonical/curriculum resets; collector cuts retain bootstrap.'})
        marker.unlink()

    @classmethod
    def load_policy(cls, folder, signature, device='cpu'):
        folder = Path(folder)
        meta = json.loads((folder / 'manifest.json').read_text())
        if ((folder / '.incomplete').exists() or meta.get('schema') != 1 or meta['signature'] != signature
                or meta['agent_sha256'] != digest(folder / 'agent.pt')):
            raise ValueError('DQN policy identity/integrity mismatch.')
        # Loading a viewer/evaluator must not reseed a learner sharing this process.
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            result = cls(signature, meta['settings'], device)
            data = torch.load(folder / 'agent.pt', map_location=result.device, weights_only=True)
            result.online.load_state_dict(data['online'])
            result.real_decisions, result.updates = data['real_decisions'], data['updates']
            result.attempts = data.get('attempts', {})
        return result

    @classmethod
    def load(cls, folder, signature, settings, replay_parameters, device='cpu', amp=False):
        folder = Path(folder)
        meta = json.loads((folder / 'manifest.json').read_text())
        if ((folder / '.incomplete').exists() or meta.get('schema') != 1 or meta['signature'] != signature
                or meta['settings'] != settings or meta['agent_sha256'] != digest(folder / 'agent.pt')
                or meta['replay_sha256'] != digest(folder / 'replay.npz')):
            raise ValueError('DQN checkpoint identity/settings/integrity mismatch.')
        result = cls(signature, settings, device, amp=amp)
        data = torch.load(folder / 'agent.pt', map_location=result.device, weights_only=True)
        result.online.load_state_dict(data['online'])
        result.target.load_state_dict(data['target'])
        result.optimizer.load_state_dict(data['optimizer'])
        result.real_decisions, result.updates, result.target_updates = data['real_decisions'], data['updates'], data['target_updates']
        result.attempts = data.get('attempts', {})
        torch.set_rng_state(data['torch_rng'].cpu())
        if data['cuda_rng'] and result.device.type == 'cuda':
            torch.cuda.set_rng_state_all([x.cpu() for x in data['cuda_rng']])
        result.rng.bit_generator.state = data['rng']
        replay = PrioritizedFrames.load(folder / 'replay.npz', replay_parameters)
        if (replay.emitted != meta['replay_emitted'] or result.real_decisions != meta['real_decisions']
                or replay.emitted != result.real_decisions):
            raise ValueError('DQN checkpoint counters do not reconcile.')
        return result, replay
