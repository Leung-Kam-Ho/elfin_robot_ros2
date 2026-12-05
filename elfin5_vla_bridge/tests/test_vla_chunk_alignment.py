import sys
from collections import deque
from types import ModuleType, SimpleNamespace

import pytest

from elfin5_vla_bridge.web_test import vla_policy
from elfin5_vla_bridge.web_test.vla_policy import SmolVLAPolicyRuntime, _ActionChunk


@pytest.fixture
def runtime(monkeypatch):
    # Exercise next_action without needing LeRobot or real cameras/robot I/O.
    constants = ModuleType("lerobot.utils.constants")
    constants.OBS_STR = "observation"
    features = ModuleType("lerobot.utils.feature_utils")
    features.build_dataset_frame = lambda _features, observation, prefix: dict(observation)
    monkeypatch.setitem(sys.modules, "lerobot", ModuleType("lerobot"))
    monkeypatch.setitem(sys.modules, "lerobot.utils", ModuleType("lerobot.utils"))
    monkeypatch.setitem(sys.modules, "lerobot.utils.constants", constants)
    monkeypatch.setitem(sys.modules, "lerobot.utils.feature_utils", features)

    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(vla_policy, "time", SimpleNamespace(monotonic=lambda: clock.now))
    controller = SmolVLAPolicyRuntime()
    controller.loaded = True
    controller.engine = SimpleNamespace(reset=lambda: None)
    controller.features = {}
    controller._cameras_fresh = lambda _observation, _status: True
    controller.start_run("dry-run", [0.0] * 7, max_joint_step_deg=1.0, watchdog_sec=0.1)
    return controller, clock


def action(value):
    return [float(value)] * 7


def tick(controller, clock):
    result = controller.next_action({}, {})
    clock.now += 1 / 15
    return result


def test_prefetched_chunk_skips_actions_overlapping_current_chunk(runtime):
    controller, clock = runtime
    controller._current_chunk = _ActionChunk(clock.now, 1, deque(map(action, range(16))))

    assert [tick(controller, clock)[0] for _ in range(10)] == list(range(10))
    assert tick(controller, clock) == action(10)
    generation, requested_at, requested_tick, _frame = controller._request_queue.get_nowait()
    assert requested_tick == 11
    controller._result_queue.put((
        generation, requested_at, requested_tick, clock.now,
        list(map(action, range(1000, 1016))), None,
    ))

    assert [tick(controller, clock)[0] for _ in range(5)] == list(range(11, 16))
    # The request was made six control ticks before the handoff; action 1000
    # describes the old observation and must never be dispatched here.
    assert tick(controller, clock) == action(1006)
    assert controller.last_error is None
    assert controller.status()["actions_skipped"] == 6
    assert controller.status()["chunks_expired"] == 0


def test_initial_chunk_skips_ticks_spent_holding_for_inference(runtime):
    controller, clock = runtime
    assert tick(controller, clock) is None
    generation, requested_at, requested_tick, _frame = controller._request_queue.get_nowait()
    assert tick(controller, clock) is None
    assert tick(controller, clock) is None
    controller._result_queue.put((
        generation, requested_at, requested_tick, clock.now,
        list(map(action, range(16))), None,
    ))
    assert tick(controller, clock) == action(3)


def test_expired_chunk_is_discarded_and_fresh_inference_requested(runtime):
    controller, clock = runtime
    assert tick(controller, clock) is None
    generation, requested_at, requested_tick, _frame = controller._request_queue.get_nowait()
    for _ in range(16):
        assert tick(controller, clock) is None
    controller._result_queue.put((
        generation, requested_at, requested_tick, clock.now,
        list(map(action, range(16))), None,
    ))
    assert tick(controller, clock) is None
    assert "expired" in controller.last_error
    assert controller.status()["chunks_expired"] == 1
    _generation, _time, new_tick, _frame = controller._request_queue.get_nowait()
    assert new_tick > requested_tick


def test_slow_control_loop_skips_elapsed_wall_time(runtime):
    controller, clock = runtime
    controller._current_chunk = _ActionChunk(clock.now, 1, deque(map(action, range(16))))
    assert tick(controller, clock) == action(0)
    # Only one more call occurred, but nine 15 Hz periods have elapsed.
    clock.now += 0.54
    assert tick(controller, clock) == action(9)


def test_camera_outage_does_not_replay_old_chunk_actions(runtime):
    controller, clock = runtime
    controller._current_chunk = _ActionChunk(clock.now, 1, deque(map(action, range(16))))
    assert tick(controller, clock) == action(0)
    controller._cameras_fresh = lambda _observation, _status: False
    assert tick(controller, clock) is None
    assert tick(controller, clock) is None
    controller._cameras_fresh = lambda _observation, _status: True
    assert tick(controller, clock) == action(3)


def test_half_speed_repeats_each_policy_target_at_15hz(runtime):
    controller, clock = runtime
    controller.start_run(
        "dry-run", [0.0] * 7, max_joint_step_deg=1.0, watchdog_sec=0.1,
        policy_speed=0.5, joint_speed=0.25,
    )
    controller._current_chunk = _ActionChunk(clock.now, 1, deque(map(action, range(16))))
    assert [tick(controller, clock)[0] for _ in range(8)] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert controller.status()["policy_speed"] == 0.5
    assert controller.status()["joint_speed"] == 0.25


def test_half_speed_prefetched_chunk_skips_six_policy_steps(runtime):
    controller, clock = runtime
    # Isolate action-index alignment from the separate two-second age limit.
    controller.max_observation_age_sec = 10.0
    controller.start_run(
        "dry-run", [0.0] * 7, max_joint_step_deg=1.0, watchdog_sec=0.1,
        policy_speed=0.5,
    )
    controller._current_chunk = _ActionChunk(clock.now, 1, deque(map(action, range(16))))
    assert [tick(controller, clock)[0] for _ in range(20)] == [value for value in range(10) for _ in range(2)]
    assert tick(controller, clock) == action(10)
    generation, requested_at, requested_tick, _frame = controller._request_queue.get_nowait()
    controller._result_queue.put((
        generation, requested_at, requested_tick, clock.now,
        list(map(action, range(1000, 1016))), None,
    ))
    assert [tick(controller, clock)[0] for _ in range(11)] == [10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15]
    assert tick(controller, clock) == action(1006)
    assert tick(controller, clock) == action(1007)


def test_slow_playback_prefetches_before_fixed_freshness_limit(runtime):
    controller, clock = runtime
    controller.start_run(
        "dry-run", [0.0] * 7, max_joint_step_deg=1.0, watchdog_sec=0.1,
        policy_speed=0.25,
    )
    controller._current_chunk = _ActionChunk(clock.now, 1, deque(map(action, range(16))))
    for _ in range(26):
        assert tick(controller, clock) is not None
    generation, requested_at, requested_tick, _frame = controller._request_queue.get_nowait()
    assert 1.5 <= requested_at - 100.0 < controller.max_observation_age_sec
    controller._result_queue.put((
        generation, requested_at, requested_tick, clock.now,
        list(map(action, range(1000, 1016))), None,
    ))
    selected = [tick(controller, clock)[0] for _ in range(12)]
    assert any(value >= 1000 for value in selected)
    assert controller.max_observation_age_sec == 2.0
    assert controller.status()["chunks_expired"] == 0


def test_reduced_joint_speed_applies_to_preview_and_live_target(runtime):
    controller, _clock = runtime
    controller.start_run(
        "dry-run", [0.0] * 7, max_joint_step_deg=1.0, watchdog_sec=0.1,
        joint_speed=0.25,
    )
    target = [10.0, -10.0, 10.0, -10.0, 10.0, -10.0, 10.0]
    expected = [0.25, -0.25, 0.25, -0.25, 0.25, -0.25, 10.0]
    assert controller.limit_joint_action(target, [0.0] * 7) == expected
    assert controller.clamp_preview(target) == expected
    assert controller.clamp_preview(target) == [0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 10.0]


@pytest.mark.parametrize("speed", [0, 0.24, 1.01, float("nan"), True])
def test_speed_must_not_exceed_original_safety_limits(runtime, speed):
    controller, _clock = runtime
    with pytest.raises(ValueError, match="0.25..1.0"):
        controller.start_run(
            "dry-run", [0.0] * 7, max_joint_step_deg=1.0, watchdog_sec=0.1,
            joint_speed=speed,
        )


def test_joint_speed_limit_does_not_mask_invalid_targets(runtime):
    controller, _clock = runtime
    with pytest.raises(ValueError, match="outside"):
        controller.limit_joint_action([181.0, 0, 0, 0, 0, 0, 0])


def test_rate_limit_gripper_clamps_policy_overshoot_to_valid_range(runtime):
    controller, clock = runtime
    controller.start_run("dry-run", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0], max_joint_step_deg=1.0, watchdog_sec=0.1)
    clock.now += 1.0
    assert controller.rate_limit_gripper([0.0] * 6 + [-6.5])[6] == 0.0
    clock.now += 1.0
    assert controller.rate_limit_gripper([0.0] * 6 + [148.2])[6] == 140.0
