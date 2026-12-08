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


def test_half_speed_interpolates_policy_targets_at_15hz(runtime):
    controller, clock = runtime
    controller.start_run(
        "dry-run", [0.0] * 7, max_joint_step_deg=1.0, watchdog_sec=0.1,
        policy_speed=0.5, joint_speed=0.25,
    )
    controller._current_chunk = _ActionChunk(clock.now, 1, deque(map(action, range(16))))
    values = [tick(controller, clock)[0] for _ in range(8)]
    assert values == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    assert controller.status()["policy_speed"] == 0.5
    assert controller.status()["joint_speed"] == 0.25


def test_quarter_speed_interpolates_smoothly_without_stair_stepping(runtime):
    controller, clock = runtime
    controller.start_run(
        "dry-run", [0.0] * 7, max_joint_step_deg=1.0, watchdog_sec=0.1,
        policy_speed=0.25,
    )
    controller._current_chunk = _ActionChunk(clock.now, 1, deque(map(action, range(16))))
    values = [tick(controller, clock)[0] for _ in range(9)]
    assert values == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])


def test_half_speed_prefetched_chunk_skips_six_policy_steps(runtime):
    controller, clock = runtime
    # Isolate action-index alignment from the separate two-second age limit.
    controller.max_observation_age_sec = 10.0
    controller.start_run(
        "dry-run", [0.0] * 7, max_joint_step_deg=1.0, watchdog_sec=0.1,
        policy_speed=0.5,
    )
    controller._current_chunk = _ActionChunk(clock.now, 1, deque(map(action, range(16))))
    assert [tick(controller, clock)[0] for _ in range(20)] == pytest.approx(
        [i * 0.5 for i in range(20)]
    )
    assert tick(controller, clock) == pytest.approx(action(10.0))
    generation, requested_at, requested_tick, _frame = controller._request_queue.get_nowait()
    controller._result_queue.put((
        generation, requested_at, requested_tick, clock.now,
        list(map(action, range(1000, 1016))), None,
    ))
    # Ticks 22..31 walk 10.5..15.0; tick 32 hands off smoothly into the
    # prefetched chunk at 6.0 (1006.0) instead of stalling on 15.0.
    assert [tick(controller, clock)[0] for _ in range(10)] == pytest.approx(
        [10.5 + i * 0.5 for i in range(10)]
    )
    assert tick(controller, clock) == pytest.approx(action(1006.0))
    assert tick(controller, clock) == pytest.approx(action(1006.5))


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
    assert controller.gripper_deadband_mm == 1.0
    clock.now += 1.0
    assert controller.rate_limit_gripper([0.0] * 6 + [50.5])[6] == 50.0
    assert controller.rate_limit_gripper([0.0] * 6 + [51.0])[6] == 51.0
    clock.now += 1.0
    assert controller.rate_limit_gripper([0.0] * 6 + [-6.5])[6] == 0.0
    clock.now += 1.0
    assert controller.rate_limit_gripper([0.0] * 6 + [148.2])[6] == 140.0


def test_smooth_joint_action_damps_jitter_and_blends_chunk_handoffs(runtime):
    controller, clock = runtime
    controller.joint_smoothing_alpha = 0.4
    controller.chunk_blend_ticks = 5
    controller.start_run("dry-run", [0.0] * 7, max_joint_step_deg=5.0, watchdog_sec=0.1)

    # EMA damps single-step joint jitter while passing gripper targets straight through.
    first = controller.smooth_joint_action([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 80.0], [0.0] * 7)
    assert first[0] == pytest.approx(0.8)
    assert first[6] == 80.0

    # Invalid out-of-range targets are still rejected before smoothing.
    with pytest.raises(ValueError, match="outside"):
        controller.smooth_joint_action([181.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0] * 7)

    # Chunk switch triggers cosine ease-in blending so a 2 deg discontinuity ramps gradually.
    controller._current_chunk = _ActionChunk(clock.now, 1, deque([action(0.0)]))
    assert tick(controller, clock) == action(0.0)
    controller._next_chunk = _ActionChunk(clock.now, 2, deque([action(2.0), action(2.0), action(2.0), action(2.0), action(2.0)]))
    jumped = tick(controller, clock)
    assert jumped == action(2.0)
    assert controller.status()["chunk_switches"] == 1

    prev = [0.0] * 7
    steps = []
    for _ in range(5):
        smoothed = controller.smooth_joint_action([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 120.0], prev)
        steps.append(smoothed[0])
        assert smoothed[6] == 120.0
        prev = smoothed
    # First tick moves gently (cosine weight ~0.095 * alpha 0.4 => ~0.076 deg, not 0.8 deg).
    assert steps[0] < 0.15
    assert steps == sorted(steps)
    assert steps[-1] > 1.0


def test_warmup_engine_runs_dummy_pass_resets_state_and_syncs_cuda(monkeypatch):
    calls = []
    built_obs = {}

    constants = ModuleType("lerobot.utils.constants")
    constants.OBS_STR = "observation"
    features_mod = ModuleType("lerobot.utils.feature_utils")

    def fake_build_frame(_features, observation, prefix):
        built_obs.update(observation)
        assert prefix == "observation"
        return {"dummy": True}

    features_mod.build_dataset_frame = fake_build_frame
    monkeypatch.setitem(sys.modules, "lerobot", ModuleType("lerobot"))
    monkeypatch.setitem(sys.modules, "lerobot.utils", ModuleType("lerobot.utils"))
    monkeypatch.setitem(sys.modules, "lerobot.utils.constants", constants)
    monkeypatch.setitem(sys.modules, "lerobot.utils.feature_utils", features_mod)

    engine = SimpleNamespace(
        reset=lambda: calls.append("engine.reset"),
        get_action=lambda frame: calls.append(("engine.get_action", frame)),
    )
    policy = SimpleNamespace(
        drop_queued_actions=lambda: calls.append("policy.drop_queued_actions")
    )
    torch_stub = SimpleNamespace(
        cuda=SimpleNamespace(synchronize=lambda: calls.append("cuda.synchronize"))
    )

    elapsed = SmolVLAPolicyRuntime._warmup_engine(
        engine=engine,
        policy=policy,
        features={},
        device="cuda",
        torch_module=torch_stub,
    )
    assert elapsed >= 0.0
    assert calls == [
        "engine.reset",
        ("engine.get_action", {"dummy": True}),
        "policy.drop_queued_actions",
        "engine.reset",
        "cuda.synchronize",
    ]
    assert built_obs["gripper_pos_mm"] == 80.0
    assert built_obs["top"].shape == (480, 640, 3)
    assert built_obs["wrist"].shape == (480, 640, 3)


def test_coalesce_gripper_close_collapses_incremental_closing_burst(runtime):
    controller, clock = runtime
    controller.start_run("dry-run", [0.0] * 6 + [90.0], max_joint_step_deg=5.0, watchdog_sec=0.1)
    # Simulate incremental demo taps: 90 -> 71 -> 57 -> 47 -> 39 -> 39 -> 80 (release later)
    chunk_actions = [
        [0.0] * 6 + [71.0],
        [0.0] * 6 + [57.0],
        [0.0] * 6 + [47.0],
        [0.0] * 6 + [39.0],
        [0.0] * 6 + [39.0],
        [0.0] * 6 + [80.0],
    ]
    controller._current_chunk = _ActionChunk(clock.now, 1, deque(chunk_actions))
    selected = tick(controller, clock)
    # Coalesces straight to 39.0 instead of firing partial 71.0 and getting rate-limited.
    assert selected[6] == pytest.approx(39.0)


def test_coordinate_gripper_close_waits_for_arm_settle_then_holds_and_refreshes(runtime):
    controller, clock = runtime
    controller.start_run("live", [0.0] * 6 + [80.0], max_joint_step_deg=1.0, watchdog_sec=0.1)
    controller.close_settle_deg = 2.0
    controller.close_settle_max_sec = 0.4
    controller.gripper_close_dwell_sec = 0.85

    # Arm joints still lag raw target by 5 deg -> defer closing gripper.
    raw_target = [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 25.0]
    lagging_limited = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 25.0]
    deferred = controller.coordinate_gripper_close(
        raw_target=raw_target, limited_target=lagging_limited, anchor=[0.0] * 6 + [80.0]
    )
    assert deferred[6] == pytest.approx(80.0)
    assert deferred[0] == pytest.approx(0.5)

    # Once arm joints are within 2 deg, close executes and triggers post-close dwell.
    clock.now += 1 / 15
    settled_limited = [4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 25.0]
    closed = controller.coordinate_gripper_close(
        raw_target=raw_target, limited_target=settled_limited, anchor=[3.5] * 6 + [80.0]
    )
    assert closed[6] == pytest.approx(25.0)

    # Load a stale pre-grasp lift chunk; during the 0.85 s dwell, next_action must hold
    # the grasp pose instead of advancing into the lift chunk.
    controller._current_chunk = _ActionChunk(
        clock.now, 1, deque([[20.0] * 6 + [25.0]] * 8)
    )
    clock.now += 0.2
    held = controller.next_action({}, {})
    assert held == pytest.approx([3.5] * 6 + [25.0])

    # After the 0.85 s dwell finishes, stale pre-grasp chunks are invalidated and a fresh
    # post-close observation is requested.
    clock.now += 0.75
    after_dwell = controller.next_action({}, {})
    assert after_dwell is None
    assert controller._current_chunk is None
    assert not controller._request_queue.empty()


def test_smooth_chunk_joints_damps_jitter_with_zero_phase_lag_and_keeps_gripper():
    # Alternating +/-1.5 deg high-frequency jitter around 60 deg + distinct gripper values.
    raw = [[60.0 + (1.5 if i % 2 == 0 else -1.5)] + [0.0] * 5 + [float(80 - 10 * i)] for i in range(6)]
    smoothed = SmolVLAPolicyRuntime._smooth_chunk_joints(raw)
    assert len(smoothed) == len(raw)
    # Interior jitter is damped by 80% (1.5 -> 0.3 deg) while gripper passes through untouched.
    assert abs(smoothed[2][0] - 60.0) == pytest.approx(0.3)
    assert abs(smoothed[3][0] - 60.0) == pytest.approx(0.3)
    assert [row[6] for row in smoothed] == [row[6] for row in raw]

    # Linear ramp has zero lag in the interior.
    ramp = [[float(i)] + [0.0] * 6 for i in range(7)]
    smoothed_ramp = SmolVLAPolicyRuntime._smooth_chunk_joints(ramp)
    assert [smoothed_ramp[i][0] for i in range(2, 5)] == pytest.approx([2.0, 3.0, 4.0])
