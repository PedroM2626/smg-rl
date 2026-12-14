import json
from dataclasses import replace

import numpy as np
import pytest

from smg_rl.frontier import FrontierArchive
from smg_rl.memory import Telemetry
from smg_rl.rewards import ProgressReward


class SnapshotBackend:
    def __init__(self, falling=False):
        self.telemetry = Telemetry((1000, 45, 0), 1, "fixture", 1, 1, 1, 0, False, False, 3, 3)
        self.memory = self
        self.falling = falling

    def sample(self):
        return self.telemetry

    def save_state(self, path):
        path.write_text(json.dumps(list(self.telemetry.position)))

    def load_state(self, path):
        self.telemetry = replace(self.telemetry, position=tuple(json.loads(path.read_text())))

    def advance(self, names):
        if self.falling:
            self.telemetry = replace(self.telemetry, position=(1000, -100, 0))


def test_archive_has_one_writer_and_releases_lock_on_close(tmp_path):
    first = FrontierArchive(tmp_path, {}, {"minimum_height": 0})
    with pytest.raises(RuntimeError, match="Another worker"):
        FrontierArchive(tmp_path, {}, {"minimum_height": 0})
    first.close()
    second = FrontierArchive(tmp_path, {}, {"minimum_height": 0})
    second.close()


def test_archive_probe_restore_integrity_and_no_reset_progress_reward(tmp_path):
    backend = SnapshotBackend()
    settings = {"minimum_height": 0, "reset_probability": 1}
    archive = FrontierArchive(tmp_path, {"game_id": "fixture", "scenario": 1}, settings)
    original = backend.sample()
    entry, probes = archive.consider(backend, original, [original] * 6, 0.1, {"episode": 1})
    assert entry["accepted"] and probes == 5 and backend.sample() == original
    assert archive.choose(np.random.default_rng(11))["file"] == entry["file"]
    progress = ProgressReward((0, 45, 0), (2000, 45, 0))
    progress.reset(original.position)
    assert progress.update(original.position)[0] == 0  # No reward for teleporting to a frontier.
    archive.state_path(entry).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="integrity"):
        archive.choose(np.random.default_rng(11))
    with pytest.raises(ValueError, match="filename"):
        archive.state_path({**entry, "file": "../outside.state"})


def test_falling_probe_is_quarantined_and_original_state_restored(tmp_path):
    backend = SnapshotBackend(falling=True)
    original = backend.sample()
    archive = FrontierArchive(tmp_path, {}, {"minimum_height": 0, "reset_probability": 1})
    entry, count = archive.consider(backend, original, [original] * 6, 0.1, {})
    assert not entry["accepted"] and count == 1
    assert backend.sample() == original
    assert archive.choose(np.random.default_rng(11)) is None
    assert (tmp_path / entry["file"]).exists()  # Rejected states are retained, never silently reused.
    unstable = [replace(original, position=(1000, 100 * i, 0)) for i in range(6)]
    assert archive.consider(backend, original, unstable, 0.2, {}) == (None, 0)


def route_archive(tmp_path, **settings):
    return FrontierArchive(tmp_path, {}, {"mode": "route", "bucket": 0.1, "capacity": 2, "window": 1,
                                          "reset_probability": 1, **settings})


def test_route_mode_keeps_only_the_furthest_buckets_and_starts_at_the_frontier(tmp_path):
    backend, archive = SnapshotBackend(), route_archive(tmp_path)
    state = backend.sample()
    first, _ = archive.consider(backend, state, [state] * 6, 0.15, {})
    assert first["accepted"] and first["cell"] == (1,)
    assert archive.consider(backend, state, [state] * 6, 0.17, {}) == (None, 0)  # Same bucket, same health.
    second, _ = archive.consider(backend, state, [state] * 6, 0.35, {})
    third, _ = archive.consider(backend, state, [state] * 6, 0.55, {})
    kept = sorted(e["cell"][0] for e in archive.entries if e["accepted"])
    assert kept == [3, 5] and not (tmp_path / first["file"]).exists()  # The lowest bucket was dropped.
    assert archive.consider(backend, state, [state] * 6, 0.05, {}) == (None, 0)  # Below every kept bucket.
    assert archive.choose(np.random.default_rng(3))["file"] == third["file"]  # Window 1: the furthest.
    assert second["file"] in {e["file"] for e in archive.entries}


def test_route_mode_replaces_a_bucket_only_with_more_health_and_skips_airborne_states(tmp_path):
    backend, archive = SnapshotBackend(), route_archive(tmp_path, capacity=4)
    hurt = replace(backend.sample(), health=1, max_health=3)
    backend.telemetry = hurt
    weak, _ = archive.consider(backend, hurt, [hurt] * 6, 0.25, {})
    healthy = replace(hurt, health=3)
    backend.telemetry = healthy
    strong, _ = archive.consider(backend, healthy, [healthy] * 6, 0.21, {})
    assert [e["file"] for e in archive.entries] == [strong["file"]] and not (tmp_path / weak["file"]).exists()
    airborne = replace(healthy, grounded=False)
    assert archive.consider(backend, airborne, [airborne] * 6, 0.45, {}) == (None, 0)


def test_route_mode_stops_probing_a_bucket_after_repeated_rejections(tmp_path):
    backend = SnapshotBackend(falling=True)
    archive = route_archive(tmp_path, max_rejections=2)
    state = backend.sample()
    for _ in range(2):
        entry, count = archive.consider(backend, state, [state] * 6, 0.3, {})
        assert not entry["accepted"] and count == 1
    assert archive.consider(backend, state, [state] * 6, 0.3, {}) == (None, 0)
    assert archive.choose(np.random.default_rng(1)) is None
