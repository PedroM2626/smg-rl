"""Measure collection throughput against the number of native Dolphin workers, without learning.

Each condition boots its own workers from the configured canonical start, takes uniformly random
actions for a fixed wall-clock window after a warm-up, and records aggregate decisions per second,
the CPU time used by the Dolphin processes, whole-machine CPU load and GPU utilisation. Resets
happen as in training and are included. Nothing is trained, no replay is written and no result
counts as a mission attempt.

Usage: python scripts/benchmark_worker_scaling.py CONFIG OUTPUT.json [--workers 1 2 4 6 8]
           [--seconds 90] [--warmup 20] [--set parallel.skip_present=true ...]
"""
import argparse
import json
import subprocess
import threading
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import psutil
import yaml

from smg_rl.actions import action_set
from smg_rl.config import load_config
from smg_rl.lean_worker import LeanWorkerFactory
from smg_rl.parallel import runtime_directory
from smg_rl.resource_memory import require_memory_headroom
from smg_rl.train import new_run
from smg_rl.vector import MeasuredSubprocVecEnv


def dolphin_cpu_seconds():
    total = 0.0
    for process in psutil.process_iter(['name']):
        if (process.info['name'] or '').lower().startswith('dolphin'):
            try:
                times = process.cpu_times()
                total += times.user + times.system
            except psutil.Error:
                pass
    return total


class GpuSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.samples, self.stop = [], threading.Event()

    def run(self):
        while not self.stop.wait(1.0):
            try:
                text = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                                      capture_output=True, text=True, timeout=5).stdout
                self.samples.append(float(text.split()[0]))
            except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                pass


def override(config, assignment):
    key, value = assignment.split('=', 1)
    target = config
    *path, last = key.split('.')
    for part in path:
        target = target[part]
    if last not in target and path != ['parallel']:
        raise KeyError(f'Unknown setting {key}')
    target[last] = yaml.safe_load(value)


def measure(original, workers, seconds, warmup, label):
    config = deepcopy(original)
    config['parallel']['workers'] = workers
    config['model_free_run'] = 'benchmark'
    run = new_run(config, f'scaling-{label}-w{workers}')
    config['paths']['user'] = str(runtime_directory(config, run) / 'template')
    require_memory_headroom()
    shape = (config['environment']['frame_stack'], config['environment']['image_size'],
             config['environment']['image_size'])
    booted = time.perf_counter()
    vector = MeasuredSubprocVecEnv([LeanWorkerFactory(config, i, str(run)) for i in range(workers)], shape,
                                   shared=False, receive_order='ordered',
                                   timeout=config['parallel']['worker_timeout'], lean=True)
    rng = np.random.default_rng(7)
    actions = len(action_set(config))
    try:
        vector.seed(7)
        vector.reset()
        boot_seconds = time.perf_counter() - booted
        for _ in range(warmup):
            vector.step(rng.integers(0, actions, workers))
        steps, resets, compute, idle, native = 0, 0, [], [], {}
        psutil.cpu_percent(interval=None)
        cpu_before, gpu = dolphin_cpu_seconds(), GpuSampler()
        gpu.start()
        started = time.perf_counter()
        while time.perf_counter() - started < seconds:
            _, _, done, infos = vector.step(rng.integers(0, actions, workers))
            for info in infos:
                for key, value in (info.get('native_diagnostics') or {}).items():
                    if key.endswith('_us'):
                        native.setdefault(key, []).append(value)
            steps += 1
            resets += int(np.sum(done))
            compute.append(vector.last_statistics['compute_ms'])
            idle.append(vector.last_statistics['barrier_idle_ms'])
        wall = time.perf_counter() - started
        machine_cpu = psutil.cpu_percent(interval=None)
        dolphin_cpu = dolphin_cpu_seconds() - cpu_before
        gpu.stop.set()
        gpu.join()
    finally:
        vector.close()
    compute, idle = np.asarray(compute), np.asarray(idle)
    return {
        'label': label, 'workers': workers, 'run': str(run), 'wall_seconds': wall, 'vector_steps': steps,
        'decisions_per_second': steps * workers / wall,
        'emulated_frames_per_second_per_worker': steps * config['parallel']['frame_skip'] / wall,
        'game_speed_per_worker': steps * config['parallel']['frame_skip'] / wall / 60.0,
        'resets': resets, 'boot_seconds': boot_seconds,
        'dolphin_cores_busy': dolphin_cpu / wall, 'machine_cpu_percent': machine_cpu,
        'logical_cpus': psutil.cpu_count(), 'gpu_utilisation_mean': float(np.mean(gpu.samples)) if gpu.samples else None,
        'worker_compute_ms_mean': compute.mean(axis=0).tolist(),
        'worker_compute_ms_p95': np.percentile(compute, 95, axis=0).tolist(),
        'barrier_idle_ms_mean': idle.mean(axis=0).tolist(),
        'available_ram_gib_after': psutil.virtual_memory().available / 2**30,
        'native_mean_us': {key: float(np.mean(values)) for key, values in sorted(native.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config')
    parser.add_argument('output')
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 2, 4, 6, 8])
    parser.add_argument('--seconds', type=float, default=90.0)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--set', action='append', default=[], help='Override, e.g. parallel.skip_present=true.')
    parser.add_argument('--label', default='baseline')
    parser.add_argument('--runs', default='runs/benchmarks/worker-scaling')
    parser.add_argument('--profiles', default='.local/benchmarks/worker-scaling/template')
    args = parser.parse_args()
    config = load_config(args.config)
    for assignment in args.set:
        override(config, assignment)
    config['paths']['runs'] = args.runs
    config['paths']['user'] = args.profiles
    config['paths']['tensorboard'] = str(Path(args.runs) / 'tensorboard')
    output = Path(args.output)
    results = json.loads(output.read_text(encoding='utf-8')) if output.exists() else []
    for workers in args.workers:
        result = measure(config, workers, args.seconds, args.warmup, args.label)
        result['overrides'] = args.set
        results.append(result)
        output.write_text(json.dumps(results, indent=2), encoding='utf-8')
        print(json.dumps({k: result[k] for k in ('label', 'workers', 'decisions_per_second', 'game_speed_per_worker',
                                                   'dolphin_cores_busy', 'machine_cpu_percent',
                                                   'gpu_utilisation_mean')}), flush=True)


if __name__ == '__main__':
    main()
