"""Barrier-free asynchronous collector for off-policy learners.

Each worker runs the existing lean_worker protocol in its own subprocess.
Unlike MeasuredSubprocVecEnv, no worker waits for slower or resetting siblings:
as soon as one or more workers reply, their observations are returned for
immediate inference and re-dispatch while all other workers stay in flight.
"""

import ctypes
import multiprocessing as mp
import os
import time
from multiprocessing.connection import wait

import cloudpickle
import numpy as np
import psutil

from smg_rl.diagnostics import StageProfiler
from smg_rl.lean_worker import lean_worker


class AsyncSubprocCollector:
    def __init__(self, env_fns, timeout=120.0, start_method='spawn'):
        if not env_fns or timeout <= 0 or not np.isfinite(timeout):
            raise ValueError('At least one environment and a positive finite timeout are required.')
        self.num_envs = len(env_fns)
        self.timeout = float(timeout)
        self.closed = False
        self.profiler = StageProfiler()
        self.in_flight = {}
        self.dispatched = np.zeros(self.num_envs, dtype=np.float64)
        self.compute_totals = np.zeros(self.num_envs, dtype=np.float64)
        self.step_counts = np.zeros(self.num_envs, dtype=np.int64)
        self.ready_batches = 0
        self.ready_total = 0
        self._seeds = [None] * self.num_envs
        context = mp.get_context(start_method)
        self.statistics = context.RawArray(ctypes.c_double, self.num_envs * 2)
        remotes, self.work_remotes = zip(*[context.Pipe() for _ in env_fns])
        self.remotes = tuple(remotes)
        self.processes = []
        keys = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
        try:
            for index, (remote, work, factory) in enumerate(zip(self.remotes, self.work_remotes, env_fns)):
                process = context.Process(
                    target=lean_worker,
                    args=(work, remote, cloudpickle.dumps(factory), self.statistics, index),
                    daemon=True,
                )
                previous = {key: os.environ.get(key) for key in keys}
                try:
                    os.environ.update({key: '1' for key in keys})
                    process.start()
                finally:
                    for key, value in previous.items():
                        if value is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = value
                self.processes.append(process)
                work.close()
            self.remotes[0].send(('get_spaces', None))
            if not self.remotes[0].poll(self.timeout):
                raise TimeoutError(f'Worker 0 did not reply with spaces within {self.timeout} seconds.')
            self.observation_space, self.action_space = self.remotes[0].recv()
        except BaseException:
            self.close()
            raise

    def seed(self, seed=None):
        if seed is None:
            self._seeds = [None] * self.num_envs
        else:
            self._seeds = [int(seed) + index for index in range(self.num_envs)]
        return list(self._seeds)

    def reset(self):
        if self.in_flight:
            raise RuntimeError('Cannot reset while asynchronous worker steps are in flight.')
        for index, remote in enumerate(self.remotes):
            remote.send(('reset', (self._seeds[index], None)))
        observations, reset_infos = [None] * self.num_envs, [None] * self.num_envs
        pending = {remote: index for index, remote in enumerate(self.remotes)}
        deadline = time.monotonic() + self.timeout
        while pending:
            remaining = max(0.0, deadline - time.monotonic())
            ready = wait(list(pending), timeout=remaining)
            if not ready:
                raise TimeoutError(f'Workers {sorted(pending.values())} did not reply to reset.')
            for remote in ready:
                index = pending.pop(remote)
                observations[index], reset_infos[index] = remote.recv()
        return observations, reset_infos

    def step_worker_async(self, index, action):
        remote = self.remotes[index]
        if remote in self.in_flight:
            raise RuntimeError(f'Worker {index} already has an asynchronous step in flight.')
        self.dispatched[index] = time.perf_counter()
        with self.profiler.measure('dispatch'):
            remote.send(('step', action))
        self.in_flight[remote] = index

    def wait_ready(self, timeout=None):
        if not self.in_flight:
            raise RuntimeError('No asynchronous worker steps are in flight.')
        limit = self.timeout if timeout is None else float(timeout)
        with self.profiler.measure('wait_ready'):
            ready = wait(list(self.in_flight), timeout=limit)
            if not ready:
                raise TimeoutError(f'Workers {sorted(self.in_flight.values())} did not reply within {limit} seconds.')
        items = []
        with self.profiler.measure('receive'):
            for remote in ready:
                index = self.in_flight.pop(remote)
                observation, reward, done, info, reset_info = remote.recv()
                compute_ms = (self.statistics[index * 2 + 1] - self.statistics[index * 2]) * 1000.0
                self.compute_totals[index] += max(0.0, compute_ms)
                self.step_counts[index] += 1
                items.append((index, observation, reward, done, info, reset_info))
        items.sort(key=lambda item: item[0])
        self.ready_batches += 1
        self.ready_total += len(items)
        return items

    def timing_snapshot(self):
        counts = np.maximum(1, self.step_counts)
        return {
            'stages': self.profiler.snapshot(),
            'step_counts': self.step_counts.tolist(),
            'mean_worker_compute_ms': (self.compute_totals / counts).tolist(),
            'mean_ready_batch_size': self.ready_total / max(1, self.ready_batches),
            'note': 'Barrier-free asynchronous off-policy collection; workers never wait on slower siblings.',
        }

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.in_flight.clear()
        for remote in self.remotes:
            try:
                remote.send(('close', None))
            except (OSError, EOFError):
                pass
        deadline = time.monotonic() + 5.0
        for process in self.processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))
            if process.is_alive():
                try:
                    parent = psutil.Process(process.pid)
                    owned = parent.children(recursive=True)
                    for child in [*owned, parent]:
                        try:
                            child.kill()
                        except psutil.NoSuchProcess:
                            pass
                except psutil.NoSuchProcess:
                    pass
                process.join(timeout=2.0)
        for remote in self.remotes:
            remote.close()
        for remote in self.work_remotes:
            remote.close()
