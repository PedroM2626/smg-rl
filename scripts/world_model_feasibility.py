"""Offline feasibility test for a learned emulator twin (world model) on DQN replay files.

Step 1, `extract`: rebuild one-step trajectories from model-free `replay.npz` files.
The replay stores frames chained by `previous` and n-step transitions. Following each
state frame to the frame whose `previous` is that state recovers the next decision, and
the one-step rewards follow from the n-step sums by back-substitution from each end.

Step 2, `train`: fit the project's `VisualWorldModel` (RSSM) on train files only and
periodically measure open-loop prediction on held-out files: image error against a
"nothing changes" baseline, reward error against a mean-reward baseline, and how well
the continuation head separates real terminal steps from ordinary steps.

Nothing here touches the emulator or a policy. Imagined rollouts are never counted as
real decisions or mission completions.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from smg_rl.world_model import VisualWorldModel


def extract(path):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive['metadata']))
        frames, ids, previous = archive['frames'], archive['frame_ids'], archive['previous']
        arrays = {k: archive[k][:meta['size']] for k in ('state', 'action', 'reward', 'horizon',
                                                           'terminal', 'assisted', 'demonstration')}
    gamma, n_step = meta['gamma'], meta['n_step']
    valid = ids >= 0
    row = {int(i): r for r, i in enumerate(ids) if i >= 0}
    successor = {}
    for r in np.flatnonzero(valid):
        if previous[r] >= 0:
            successor[int(previous[r])] = int(ids[r])
    by_state = {int(s): t for t, s in enumerate(arrays['state'])}
    starts = [t for t, s in enumerate(arrays['state'])
              if int(s) in row and int(previous[row[int(s)]]) not in by_state]
    episodes = []
    for t in starts:
        chain = []
        while t is not None and int(arrays['state'][t]) in row:
            chain.append(t)
            following = successor.get(int(arrays['state'][t]))
            t = by_state.get(following) if following is not None else None
        if len(chain) < 2:
            continue
        last = chain[-1]
        final = successor.get(int(arrays['state'][last]))
        if final is None or final not in row:
            chain, final = chain[:-1], int(arrays['state'][last])
        horizon = arrays['horizon'][chain]
        if horizon[-1] != 1 or (horizon[:-2] != n_step).any():
            continue  # A clipped or interrupted fragment; one-step rewards are not recoverable.
        n_rewards = arrays['reward'][chain].astype(np.float64)
        rewards = np.zeros(len(chain))
        for i in range(len(chain) - 1, -1, -1):
            later = sum(gamma ** k * rewards[i + k] for k in range(1, int(horizon[i])))
            rewards[i] = n_rewards[i] - later
        images = np.stack([frames[row[int(arrays['state'][t])]] for t in chain] + [frames[row[final]]])
        if arrays['assisted'][chain].any() or arrays['demonstration'][chain].any():
            continue
        episodes.append({'images': images, 'actions': arrays['action'][chain].astype(np.int64),
                         'rewards': rewards.astype(np.float32),
                         'terminated': np.r_[np.zeros(len(chain) - 1, bool), bool(arrays['terminal'][last])],
                         'starts_at_reset': previous[row[int(arrays['state'][chain[0]])]] < 0})
    return episodes, meta


def save_split(episodes, path, source):
    lengths = np.array([len(e['actions']) for e in episodes])
    np.savez(path, images=np.concatenate([e['images'] for e in episodes]),
             actions=np.concatenate([e['actions'] for e in episodes]),
             rewards=np.concatenate([e['rewards'] for e in episodes]),
             terminated=np.concatenate([e['terminated'] for e in episodes]),
             lengths=lengths, starts_at_reset=np.array([e['starts_at_reset'] for e in episodes]),
             source=np.asarray(json.dumps(source)))


class Episodes:
    def __init__(self, paths, rng):
        parts = [np.load(p) for p in paths]
        self.images = np.concatenate([p['images'] for p in parts])
        self.lengths = np.concatenate([p['lengths'] for p in parts])
        self.reset = np.concatenate([p['starts_at_reset'] for p in parts])
        self.actions = np.concatenate([p['actions'] for p in parts])
        self.rewards = np.concatenate([p['rewards'] for p in parts])
        self.terminated = np.concatenate([p['terminated'] for p in parts])
        self.step_offset = np.r_[0, np.cumsum(self.lengths)[:-1]]
        self.frame_offset = self.step_offset + np.arange(len(self.lengths))
        self.rng = rng

    @property
    def steps(self):
        return int(self.lengths.sum())

    def batch(self, size, length, terminal_fraction=0.3):
        out = {k: [] for k in ('images', 'actions', 'rewards', 'terminated', 'mask', 'is_first')}
        ended = np.flatnonzero(self.terminated[self.step_offset + self.lengths - 1])
        for _ in range(size):
            tail = len(ended) and self.rng.random() < terminal_fraction
            e = int(self.rng.choice(ended)) if tail else int(self.rng.integers(len(self.lengths)))
            n = int(self.lengths[e])
            start = max(0, n - length) if tail else int(self.rng.integers(max(1, n - length + 1)))
            available = min(length, n - start)
            s, f = self.step_offset[e] + start, self.frame_offset[e] + start
            images = self.images[f:f + available + 1]
            pad = length - available
            out['images'].append(np.concatenate([images, np.repeat(images[-1:], pad, 0)]))
            for key, source in (('actions', self.actions), ('rewards', self.rewards), ('terminated', self.terminated)):
                out[key].append(np.pad(source[s:s + available], (0, pad)))
            out['mask'].append(np.r_[np.ones(available, np.float32), np.zeros(pad, np.float32)])
            first = np.zeros(length + 1, bool)
            first[0] = start == 0 and bool(self.reset[e])
            out['is_first'].append(first)
        batch = {k: np.stack(v) for k, v in out.items()}
        batch['scenario'] = np.ones((size, 1), np.float32)
        return batch


def tensors(batch, device):
    return {k: torch.as_tensor(v, device=device) for k, v in batch.items()}


@torch.no_grad()
def open_loop(model, batch, context, horizon, reward_mean):
    """Observe `context` real frames, then predict `horizon` steps from actions alone."""
    images, actions, scenario = batch['images'], batch['actions'], batch['scenario']
    b = images.shape[0]
    embedding = model.encode(images[:, :context + 1].reshape(-1, 1, model.size, model.size)).reshape(b, context + 1, -1)
    state, _, _ = model.observe(embedding[:, 0], torch.zeros(b, dtype=torch.long, device=images.device),
                                model.initial(b), scenario, batch['is_first'][:, 0], sample=False)
    for t in range(context):
        state, _, _ = model.observe(embedding[:, t + 1], actions[:, t], state, scenario,
                                    batch['is_first'][:, t + 1], sample=False)
    last = images[:, context].float()[:, None] / 255
    rows = []
    alive = torch.ones(b, device=images.device)
    for k in range(horizon):
        t = context + k
        state = model.imagine_step(state, actions[:, t], scenario, sample=False)
        feature = model.feature(state, scenario)
        target = images[:, t + 1].float()[:, None] / 255
        valid = batch['mask'][:, t] * alive
        rows.append({'mse': (model.decode(feature) - target).square().mean((1, 2, 3)),
                     'copy_mse': (last - target).square().mean((1, 2, 3)),
                     'reward_error': (model.predict_reward(feature) - batch['rewards'][:, t]).abs(),
                     'reward_baseline': (reward_mean - batch['rewards'][:, t]).abs(),
                     'end_probability': 1 - model.continuation(feature).squeeze(-1).sigmoid(),
                     'terminal': batch['terminated'][:, t].float(), 'valid': valid})
        alive = alive * (1 - batch['terminated'][:, t].float())
    return rows


def auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    positive = labels.astype(bool)
    if positive.sum() == 0 or (~positive).sum() == 0:
        return None
    return float((ranks[positive].sum() - positive.sum() * (positive.sum() + 1) / 2) / (positive.sum() * (~positive).sum()))


def evaluate(model, data, device, settings, reward_mean, batches=24):
    context, horizons = settings['context'], settings['horizons']
    longest = max(horizons)
    totals = {h: {k: [] for k in ('mse', 'copy_mse', 'reward_error', 'reward_baseline')} for h in horizons}
    ends, labels = [], []
    state = data.rng.bit_generator.state
    data.rng = np.random.default_rng(12345)  # The same held-out windows at every evaluation.
    for _ in range(batches):
        batch = tensors(data.batch(32, context + longest, terminal_fraction=0.3), device)
        rows = open_loop(model, batch, context, longest, reward_mean)
        for k, row in enumerate(rows, 1):
            keep = row['valid'].bool().cpu().numpy()
            for h in horizons:
                if k == h:
                    for key in totals[h]:
                        totals[h][key] += row[key].cpu().numpy()[keep].tolist()
            ends += row['end_probability'].cpu().numpy()[keep].tolist()
            labels += row['terminal'].cpu().numpy()[keep].tolist()
    data.rng.bit_generator.state = state
    result = {f'h{h}': {key: float(np.mean(v)) for key, v in values.items()} for h, values in totals.items()}
    result['terminal_auc'] = auc(np.array(ends), np.array(labels))
    result['terminal_steps'] = int(sum(labels))
    return result


def train(args):
    settings = json.loads(Path(args.settings).read_text()) if args.settings else {}
    settings = {'deterministic_size': 512, 'stochastic_size': 32, 'embedding_size': 256, 'hidden_size': 512,
                'channels': 32, 'ensemble_size': 2, 'reconstruction_weight': 3528.0, 'terminal_weight': 5.0,
                'terminal_reward_weight': 5.0, 'prior_prediction_weight': 0.5, 'open_loop_training_horizon': 8,
                'open_loop_training_weight': 0.5, 'free_nats': 1.0, 'lr': 3e-4, 'batch': 16, 'length': 48,
                'context': 8, 'horizons': [1, 4, 8, 16, 32], **settings}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    train_data, held_out = Episodes(args.train, rng), Episodes(args.validation, np.random.default_rng(1))
    reward_mean = float(train_data.rewards.mean())
    model = VisualWorldModel(84, 1, args.actions, settings).to(device)
    # Predicted rewards are clamped to the range seen in real training data, as in online training.
    model.reward_low.fill_(float(train_data.rewards.min()))
    model.reward_high.fill_(float(train_data.rewards.max()))
    optimizer = torch.optim.Adam(model.parameters(), lr=settings['lr'], eps=1e-6)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    log = (output / 'metrics.jsonl').open('a', encoding='utf-8')
    header = {'settings': settings, 'train_steps': train_data.steps, 'train_episodes': len(train_data.lengths),
              'validation_steps': held_out.steps, 'validation_episodes': len(held_out.lengths),
              'reward_mean': reward_mean, 'train_files': args.train, 'validation_files': args.validation}
    log.write(json.dumps(header) + '\n')
    print(json.dumps(header), flush=True)
    begin, update = time.time(), 0
    while time.time() - begin < args.minutes * 60:
        batch = tensors(train_data.batch(settings['batch'], settings['length']), device)
        loss, metrics, _, _ = model.loss(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1000.0)
        optimizer.step()
        update += 1
        if update % args.evaluate_every == 0 or time.time() - begin >= args.minutes * 60:
            model.eval()
            result = evaluate(model, held_out, device, settings, reward_mean)
            model.train()
            row = {'update': update, 'minutes': round((time.time() - begin) / 60, 1),
                   'train_loss': metrics['loss'], 'train_image_mse': metrics['posterior_image_mse'], **result}
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(json.dumps(row), flush=True)
            torch.save({'model': model.state_dict(), 'settings': settings, 'actions': args.actions,
                        'update': update}, output / 'world-model.pt')


def rollout_video(args):
    from PIL import Image

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = VisualWorldModel(84, 1, checkpoint['actions'], checkpoint['settings']).to(device).eval()
    model.load_state_dict(checkpoint['model'])
    data = Episodes(args.validation, np.random.default_rng(args.seed))
    context, horizon = checkpoint['settings']['context'], args.horizon
    batch = tensors(data.batch(4, context + horizon, terminal_fraction=0.5), device)
    with torch.no_grad():
        b = 4
        embedding = model.encode(batch['images'][:, :context + 1].reshape(-1, 1, 84, 84)).reshape(b, context + 1, -1)
        state, _, _ = model.observe(embedding[:, 0], torch.zeros(b, dtype=torch.long, device=device),
                                    model.initial(b), batch['scenario'], batch['is_first'][:, 0], sample=False)
        for t in range(context):
            state, _, _ = model.observe(embedding[:, t + 1], batch['actions'][:, t], state, batch['scenario'],
                                        batch['is_first'][:, t + 1], sample=False)
        frames = []
        for k in range(horizon):
            t = context + k
            state = model.imagine_step(state, batch['actions'][:, t], batch['scenario'], sample=False)
            imagined = (model.decode(model.feature(state, batch['scenario'])) * 255).clamp(0, 255).byte()[:, 0]
            real = batch['images'][:, t + 1]
            tiles = [torch.cat([real[i], imagined[i]], 1) for i in range(b)]
            frame = torch.cat(tiles, 0).cpu().numpy()
            frames.append(np.kron(frame, np.ones((3, 3), np.uint8)))
    images = [Image.fromarray(f) for f in frames]
    images[0].save(args.video, save_all=True, append_images=images[1:], duration=200, loop=0)
    print(args.video)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    e = commands.add_parser('extract')
    e.add_argument('replay')
    e.add_argument('output')
    t = commands.add_parser('train')
    t.add_argument('--train', nargs='+', required=True)
    t.add_argument('--validation', nargs='+', required=True)
    t.add_argument('--output', required=True)
    t.add_argument('--actions', type=int, default=8)
    t.add_argument('--minutes', type=float, default=60)
    t.add_argument('--evaluate-every', type=int, default=1000)
    t.add_argument('--settings')
    t.add_argument('--seed', type=int, default=7)
    v = commands.add_parser('video')
    v.add_argument('checkpoint')
    v.add_argument('--validation', nargs='+', required=True)
    v.add_argument('--video', required=True)
    v.add_argument('--horizon', type=int, default=32)
    v.add_argument('--seed', type=int, default=3)
    args = parser.parse_args()
    if args.command == 'extract':
        episodes, meta = extract(args.replay)
        save_split(episodes, args.output, {'replay': args.replay, 'n_step': meta['n_step'], 'gamma': meta['gamma']})
        lengths = [len(x['actions']) for x in episodes]
        print(json.dumps({'episodes': len(episodes), 'steps': int(sum(lengths)),
                          'terminated': int(sum(x['terminated'][-1] for x in episodes)),
                          'from_reset': int(sum(x['starts_at_reset'] for x in episodes)),
                          'median_length': float(np.median(lengths))}))
    elif args.command == 'train':
        train(args)
    else:
        rollout_video(args)


if __name__ == '__main__':
    main()
