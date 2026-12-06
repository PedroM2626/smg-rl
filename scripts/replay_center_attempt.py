"""Record a canonical-start replay of a saved worker episode action trace.

The trace names the actions a trained policy selected, decision by decision. Replaying them
through the same motor profile, environment and native backend reproduces that attempt without
loading the weights that produced it, so a mid-training attempt can be shown even when its
checkpoint was not retained.
"""

import argparse
import csv
import json
import os
from copy import deepcopy
from pathlib import Path

import numpy as np

from smg_rl.actions import action_name, action_set
from smg_rl.checkpoints import digest
from smg_rl.config import load_config
from smg_rl.diagnostics import atomic_json
from smg_rl.env import GalaxyEnv
from smg_rl.native import NativeDolphin
from smg_rl.parallel import runtime_directory
from smg_rl.policy_video import VideoBackend
from smg_rl.train import new_run

os.chdir(Path(__file__).resolve().parents[1])


def action_index(name, config):
    for index in range(len(action_set(config))):
        if action_name(index, config) == name:
            return index
    raise ValueError(f'Unknown recorded action: {name!r}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode-csv', required=True)
    parser.add_argument('--config', default='config/center-altbtr-novelty-20261113.yaml')
    parser.add_argument('--label', default='RECORDED ATTEMPT REPLAY | 99.20% route | block 82')
    args = parser.parse_args()
    source_path = Path(args.episode_csv).resolve()
    source = list(csv.DictReader(source_path.open(encoding='utf-8')))
    if not source or source[0]['action'] != 'reset':
        raise ValueError('The trace must start with the canonical reset row.')
    decisions = source[1:]
    if any(row['action'] == 'reset' for row in decisions):
        raise ValueError('The trace contains more than one reset.')
    config = load_config(args.config)
    config['model_free_run'] = 'evaluation'
    config['replay']['enabled'] = False
    config['frontier'] = {'enabled': False}
    run = new_run(config, 'replay-center-attempt')
    config['paths']['user'] = str(runtime_directory(config, run) / 'template')
    native_config = deepcopy(config)
    native_config['parallel'].update(frame_skip=2, native_capture='full')
    backend = NativeDolphin(native_config)
    name = config['variations'][0]['name']
    video = VideoBackend(backend, run / 'policy.mp4', args.label,
                         decision_frames=config['parallel']['frame_skip'])
    calibration = json.loads(Path(config['paths']['calibration']).read_text(encoding='utf-8'))
    goal = calibration['variations'][name]['goal']
    result = {
        'state': 'running',
        'scope': 'Canonical-start deterministic replay of a recorded policy action trace; no weights, '
                 'no learning and no training-success accounting.',
        'source_episode': str(source_path),
        'source_sha256': digest(source_path),
        'source_decisions': len(decisions),
        'modes': 'recorded policy actions applied through the configured motor profile and native backend',
        'video': str((run / 'policy.mp4').resolve()),
    }
    atomic_json(run / 'replay.json', result)
    print(json.dumps({'replay_run': str(run), 'source_decisions': len(decisions)}), flush=True)
    env = None
    deviations, health_mismatches, frame_mismatches = [], 0, 0
    try:
        env = GalaxyEnv(config, video, run / 'worker-00', memory=backend.memory, intrinsic=False,
                        variation=0)
        observation, _ = env.reset(seed=0, options={'variation': 0, 'full_start': True})
        video.episode, video.step, video.last_action = 1, 0, 'reset'
        video.policy_image = observation['image'][-1].copy()
        video.policy_stack = observation['image'].copy()
        video.policy_q_values = None
        video.policy_probabilities = None
        video.last_controls = ()
        video.telemetry = env.telemetry
        video.frame()
        info, terminated, truncated = {}, False, False
        for step, row in enumerate(decisions):
            video.policy_image = observation['image'][-1].copy()
            video.policy_stack = observation['image'].copy()
            video.policy_action_source = 'recorded_attempt_action_trace'
            video.policy_epsilon = None
            observation, _, terminated, truncated, info = env.step(
                action_index(row['action'], config))
            position = np.asarray(env.telemetry.position, dtype=np.float64)
            recorded = np.array([float(row[key]) for key in ('x', 'y', 'z')])
            deviations.append(float(np.linalg.norm(position - recorded)))
            health_mismatches += int(env.telemetry.health != int(row['health']))
            frame_mismatches += int(env.telemetry.scene_frame != int(row['scene_frame']))
            if terminated or truncated:
                break
        final = env.telemetry
        outcome = ('star' if final.complete else 'goal_reached' if info.get('goal_reached')
                   else 'death' if final.dead else 'timeout' if truncated else 'budget_cut')
        last = decisions[min(len(deviations), len(decisions)) - 1]
        result.update(
            state='completed',
            replay_decisions=len(deviations),
            replay_final={
                'outcome': outcome,
                'route_prefix_progress': info.get('route_prefix_progress'),
                'maximum_geometric_projection_percent': 100 * info.get('best_progress', 0.0),
                'position': list(final.position),
                'health': final.health,
                'scene_frame': final.scene_frame,
                'grounded': final.grounded,
                'goal_distance': float(np.linalg.norm(np.subtract(final.position, goal))),
            },
            source_final={
                'route_prefix_progress': float(last['route_prefix_progress']),
                'position': [float(last[key]) for key in ('x', 'y', 'z')],
                'health': int(last['health']),
                'scene_frame': int(last['scene_frame']),
                'outcome': last['outcome'],
            },
            exact_replay=bool(len(deviations) == len(decisions) and max(deviations) <= 0.01
                              and not health_mismatches and not frame_mismatches),
            max_position_deviation=max(deviations),
            health_mismatches=health_mismatches,
            scene_frame_mismatches=frame_mismatches,
        )
    except BaseException as exc:
        result.update(state='failed', error=repr(exc))
        raise
    finally:
        try:
            (env or video).close()
        finally:
            result['frames_written'] = video.frames_written
            if not deviations:
                result.setdefault('max_position_deviation', None)
            atomic_json(run / 'replay.json', result)
    print(json.dumps({key: result[key] for key in (
        'state', 'replay_decisions', 'exact_replay', 'max_position_deviation', 'replay_final',
        'video')}), flush=True)
    return run


if __name__ == '__main__':
    main()
