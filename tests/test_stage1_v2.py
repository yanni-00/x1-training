"""CPU verification suite for exp_003 F1 100 Hz Stage 1 v2 base retrain (no Isaac Gym)."""

import math
import py_compile
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid.f1_ankle_limit import DEFAULT_MAP_DIR, SIDES, load_ankle_workspace  # noqa: E402
from humanoid.f1_contract import (  # noqa: E402
    ROBOT_CONTRACT,
    apply_identification,
    assert_training_admission,
    validate_identification,
)
from humanoid.f1_stage1_v2_spec import (  # noqa: E402
    ANKLE_LIMIT_JOINT_LIMIT_RAD,
    ANKLE_MOTOR_MARGIN_SCALE_RAD,
    ANKLE_MOTOR_MARGIN_THRESHOLD_RAD,
    ANKLE_MOTOR_MARGIN_WEIGHT,
    ANKLE_PITCH_SOFT_LOWER_RAD,
    ANKLE_PITCH_SOFT_LOWER_SCALE_RAD,
    ANKLE_PITCH_SOFT_LOWER_WEIGHT,
    DELAY_SEGMENTS,
    EXPERIMENT_NAME,
    FORWARD_PROGRESS_BONUS_SCALE,
    FORWARD_TURN_PROGRESS_BONUS_SCALE,
    ITERATIONS,
    LATERAL_PROGRESS_BONUS_SCALE,
    LATERAL_SWING_DIRECTION_WEIGHT,
    RECIPE,
    SEGMENT_ITERATIONS,
    SWING_JOINT_DELTA,
    WARM_START_ITERATIONS,
    WARM_START_SEGMENT_ITERATIONS,
    ankle_motor_margin_term,
    ankle_pitch_soft_lower_term,
    symmetric_velocity_progress_bonus,
)


def _install_isaacgym_stub():
    """Minimal module stubs so config/env classes can be imported on CPU-only machines."""
    if 'isaacgym' not in sys.modules:
        ig = types.ModuleType('isaacgym')
        ig.gymtorch = types.SimpleNamespace()
        ig.gymapi = types.SimpleNamespace()
        ig.gymutil = types.SimpleNamespace()
        tu = types.ModuleType('isaacgym.torch_utils')
        tu.quat_rotate_inverse = lambda q, v: v
        tu.quat_apply = lambda q, v: v
        tu.torch_rand_float = lambda a, b, shape, device=None: torch.zeros(shape, device=device)
        tu.get_axis_params = lambda *args, **kwargs: None
        tu.to_torch = lambda x, device=None, dtype=None: torch.as_tensor(x, device=device, dtype=dtype)
        tu.normalize = lambda x, eps=1e-9: x / x.norm(p=2, dim=-1).clamp(min=eps).unsqueeze(-1)
        tu.__all__ = ['quat_rotate_inverse', 'quat_apply', 'torch_rand_float',
                      'get_axis_params', 'to_torch', 'normalize']
        ig.torch_utils = tu
        sys.modules['isaacgym'] = ig
        sys.modules['isaacgym.torch_utils'] = tu
        sys.modules['isaacgym.gymtorch'] = ig.gymtorch
        sys.modules['isaacgym.gymapi'] = ig.gymapi
        sys.modules['isaacgym.gymutil'] = ig.gymutil
    for optional in ('wandb', 'tensorboard', 'tensorboardX'):
        if optional not in sys.modules:
            sys.modules[optional] = types.ModuleType(optional)
    if 'isaacgym.terrain_utils' not in sys.modules:
        sys.modules['isaacgym.terrain_utils'] = types.ModuleType('isaacgym.terrain_utils')
    if 'scipy' not in sys.modules:
        sc = types.ModuleType('scipy')
        sc.interpolate = types.ModuleType('scipy.interpolate')
        sys.modules['scipy'] = sc
        sys.modules['scipy.interpolate'] = sc.interpolate
    if 'torch.utils.tensorboard' not in sys.modules:
        tb = types.ModuleType('torch.utils.tensorboard')
        tb.SummaryWriter = object
        sys.modules['torch.utils.tensorboard'] = tb


def test_admission_and_identification_dr():
    physical = assert_training_admission()
    validated = validate_identification()
    assert physical == validated

    joints = physical['joints']
    assert set(joints) == set(ROBOT_CONTRACT['joint_names'])
    for name, spec in joints.items():
        for key in ('armature', 'coulomb', 'viscous'):
            rng = spec[key + '_range']
            assert isinstance(rng, list) and len(rng) == 2, (name, key, rng)
            assert rng[0] < rng[1], f'{name}.{key}_range must be non-degenerate: {rng}'
            assert rng[0] <= spec[key] <= rng[1], (name, key, spec[key], rng)

    for suffix in ('hip_pitch_joint', 'hip_roll_joint', 'hip_yaw_joint',
                   'knee_pitch_joint', 'ankle_pitch_joint', 'ankle_roll_joint'):
        assert joints['left_' + suffix] == joints['right_' + suffix], suffix

    assert joints['left_ankle_pitch_joint']['armature_range'] == [0.17, 0.42]
    assert joints['left_ankle_roll_joint']['armature_range'] == [0.052, 0.14]
    assert joints['left_hip_pitch_joint']['coulomb'] == 0.85
    assert joints['left_hip_pitch_joint']['coulomb_range'] == [0.45, 1.45]
    assert joints['left_hip_roll_joint']['viscous_range'] == [0.04, 0.65]
    assert joints['left_hip_yaw_joint']['viscous_range'] == [0.02, 0.15]
    assert joints['left_knee_pitch_joint']['viscous'] == 0.4
    assert joints['left_knee_pitch_joint']['viscous_range'] == [0.05, 1.5]
    assert joints['left_knee_pitch_joint']['coulomb'] == 0.338
    assert joints['left_knee_pitch_joint']['coulomb_range'] == [0.25, 0.7]
    assert physical['action_and_feedback_delay']['action_steps'] == [2, 12]
    assert physical['action_and_feedback_delay']['joint_feedback_steps'] == [0, 10]
    assert physical['delivery']['enabled'] is True
    assert math.isclose(physical['delivery']['tau_s'], 0.002, rel_tol=1e-9)
    print('[PASS] test_admission_and_identification_dr')


def test_swing_reference_geometry_and_symmetry():
    assert len(SWING_JOINT_DELTA) == 12
    for pitch_idx in (0, 3, 4):
        assert SWING_JOINT_DELTA[pitch_idx] == SWING_JOINT_DELTA[pitch_idx + 6]
    for anti_idx in (1, 2, 5):
        assert SWING_JOINT_DELTA[anti_idx] == -SWING_JOINT_DELTA[anti_idx + 6]

    left_sum = SWING_JOINT_DELTA[0] + SWING_JOINT_DELTA[3] + SWING_JOINT_DELTA[4]
    right_sum = SWING_JOINT_DELTA[6] + SWING_JOINT_DELTA[9] + SWING_JOINT_DELTA[10]
    assert abs(left_sum) < 1e-12 and abs(right_sum) < 1e-12, (left_sum, right_sum)

    default_ap = ROBOT_CONTRACT['initial_pose']['default_joint_angles']['left_ankle_pitch_joint']
    peak_ap = default_ap + SWING_JOINT_DELTA[4]
    assert peak_ap > ANKLE_PITCH_SOFT_LOWER_RAD + 0.09, (peak_ap, ANKLE_PITCH_SOFT_LOWER_RAD)
    print(f'[PASS] test_swing_reference_geometry_and_symmetry (peak_ref_ankle_pitch={peak_ap:+.4f} rad)')


def test_measured_pose_motor_margin_and_symmetry():
    ws = load_ankle_workspace(
        DEFAULT_MAP_DIR, device='cpu',
        joint_limit_rad=ANKLE_LIMIT_JOINT_LIMIT_RAD,
    )
    # Exact L/R mirror symmetry: motor_margin((p, r), 'left') == motor_margin((p, -r), 'right')
    q_left = torch.tensor([
        [0.0, 0.0],
        [-0.20350064, 0.0],
        [-0.38, 0.15],
        [-0.45, 0.15],
        [0.40, -0.15],
        [-0.60, 0.0],  # past -0.552 dead-center -> unreachable
    ], dtype=torch.float64)
    q_right = torch.stack((q_left[:, 0], -q_left[:, 1]), dim=-1)
    ml = ws.motor_margin(q_left, 'left')
    mr = ws.motor_margin(q_right, 'right')
    assert torch.allclose(ml, mr, atol=1e-12), (ml, mr)

    # Inside safe operating zone -> zero penalty
    term = ankle_motor_margin_term(ml, mr, ANKLE_MOTOR_MARGIN_THRESHOLD_RAD, ANKLE_MOTOR_MARGIN_SCALE_RAD)
    assert term[0].item() == 0.0  # neutral (+0.995)
    assert term[1].item() == 0.0  # stand (+1.041)
    assert term[2].item() == 0.0  # (-0.38, ±0.15) (+0.492 >= 0.35)
    # Near boundary -> positive linear penalty growing with intrusion
    assert term[3].item() > 1.5   # (-0.45, ±0.15) m_margin=0.247 -> ~2.06
    assert term[4].item() > 3.0   # (+0.40, ∓0.15) m_margin=0.186 -> ~3.29
    assert term[5].item() > 15.0  # unreachable -> -0.5236 -> large penalty
    assert ANKLE_MOTOR_MARGIN_WEIGHT == -1.0
    print('[PASS] test_measured_pose_motor_margin_and_symmetry')


def test_ankle_pitch_soft_lower_reward():
    p = torch.tensor([
        [0.0, -0.2035],
        [-0.38, -0.38],
        [-0.43, -0.38],
        [-0.43, -0.43],
        [-0.48, -0.30],
    ], dtype=torch.float64)
    term = ankle_pitch_soft_lower_term(p, ANKLE_PITCH_SOFT_LOWER_RAD, ANKLE_PITCH_SOFT_LOWER_SCALE_RAD)
    assert abs(term[0].item()) < 1e-12
    assert abs(term[1].item()) < 1e-12
    assert abs(term[2].item() - 1.0) < 1e-12
    assert abs(term[3].item() - 2.0) < 1e-12
    assert abs(term[4].item() - 2.0) < 1e-12
    assert ANKLE_PITCH_SOFT_LOWER_WEIGHT == -1.0
    print('[PASS] test_ankle_pitch_soft_lower_reward')


def test_symmetric_velocity_progress_bonus():
    cmds = torch.tensor([
        [0.4, 0.0, 0.0],    # 0: pure forward exact
        [0.4, 0.0, 0.0],    # 1: pure forward half
        [0.4, 0.0, 0.0],    # 2: pure forward fallen/stationary
        [0.0, 0.4, 0.0],    # 3: pure lateral + exact
        [0.0, -0.4, 0.0],   # 4: pure lateral - exact (mirror)
        [0.0, 0.4, 0.0],    # 5: pure lateral fallen/stationary -> 0 (no reward hack!)
        [0.0, 0.4, 0.0],    # 6: pure lateral wrong sign -> 0
        [0.4, 0.0, 0.3],    # 7: forward + turn exact -> 0.5
        [0.0, 0.0, 0.0],    # 8: stand -> 0
        [-0.3, 0.0, 0.0],   # 9: backward -> 0
    ], dtype=torch.float64)
    vels = torch.tensor([
        [0.4, 0.0, 0.0],
        [0.2, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.4, 0.0],
        [0.0, -0.4, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, -0.2, 0.0],
        [0.4, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [-0.3, 0.0, 0.0],
    ], dtype=torch.float64)
    got = symmetric_velocity_progress_bonus(cmds, vels)
    expected = torch.tensor([1.0, 0.5, 0.0, 1.0, 1.0, 0.0, 0.0, 0.5, 0.0, 0.0], dtype=torch.float64)
    assert torch.allclose(got, expected, atol=1e-12), (got, expected)
    assert FORWARD_PROGRESS_BONUS_SCALE == LATERAL_PROGRESS_BONUS_SCALE == 1.0
    assert FORWARD_TURN_PROGRESS_BONUS_SCALE == 0.5
    print('[PASS] test_symmetric_velocity_progress_bonus')


def test_config_delta_gate_and_apply_identification():
    _install_isaacgym_stub()
    from humanoid.envs.f1.f1_identified_forward_progress_100hz import identified_configs
    from humanoid.envs.f1.f1_stage1_v2_100hz import (
        F1Stage1V2Env,
        assert_stage1_v2_deltas,
        stage1_v2_configs,
    )

    physical = validate_identification()
    r14_cfg, r14_ppo = identified_configs(physical)
    v2_cfg, v2_ppo = stage1_v2_configs(physical, delay_curriculum=True)
    diff = assert_stage1_v2_deltas(r14_cfg, v2_cfg, v2_ppo, r14_ppo)
    assert len(diff) == 17, sorted(diff)

    # Confirm q_des hard clamp is OFF, ungated lateral_swing_direction is OFF,
    # symmetric velocity progress is ON, lin_vel_x retains X1 Stage 1 [-0.4, 1.2],
    # and _resample_walk_sagittal_command is overridden to bypass 0.4 pinning.
    assert v2_cfg.env.ankle_limit_enabled is False
    assert v2_cfg.rewards.scales.lateral_swing_direction == 0.0 == LATERAL_SWING_DIRECTION_WEIGHT
    assert v2_cfg.rewards.forward_progress_bonus_scale == 1.0
    assert v2_cfg.rewards.lateral_progress_bonus_scale == 1.0
    assert list(v2_cfg.commands.ranges.lin_vel_x) == [-0.4, 1.2]
    assert '_resample_walk_sagittal_command' in F1Stage1V2Env.__dict__
    assert '_forward_progress_bonus' in F1Stage1V2Env.__dict__
    assert v2_cfg.rewards.scales.ankle_pitch_soft_lower == -1.0
    assert v2_cfg.rewards.scales.ankle_motor_margin == -1.0

    # Confirm warm-start 3000-update config passes delta gate & verifies bundled r11 parent.
    ws_cfg, ws_ppo = stage1_v2_configs(
        physical,
        delay_curriculum=True,
        init_mode='warm_start_r11',
        segment_iterations=WARM_START_SEGMENT_ITERATIONS,
    )
    assert_stage1_v2_deltas(r14_cfg, ws_cfg, ws_ppo, r14_ppo, expected_iterations=WARM_START_ITERATIONS)
    assert ws_ppo.runner.max_iterations == WARM_START_ITERATIONS == 3000
    assert ws_cfg.env.checkpoint_extra['init'] == 'warm_start_r11'
    assert ws_cfg.env.checkpoint_extra['lateral_swing_direction_weight'] == 0.0
    import json
    from humanoid.scripts.train_stage1_v2_100hz import PARENT_FILE, verify_r11_parent
    record = json.loads(PARENT_FILE.read_text(encoding='utf-8'))
    verify_r11_parent(ROOT / 'assets/warm_start/model_6000.pt', record)

    # Confirm Q3 Stage 1 core invariants untouched.
    assert v2_cfg.commands.heading_command is True
    assert v2_cfg.commands.curriculum is False
    assert v2_cfg.rewards.cycle_time == 0.7
    assert v2_cfg.rewards.target_feet_height == 0.03
    assert v2_cfg.rewards.target_feet_height_max == 0.06
    assert v2_cfg.rewards.scales.foot_slip == -1.0
    assert v2_cfg.rewards.scales.joint_symmetry == 0.0
    assert v2_cfg.control.decimation == 10
    assert v2_cfg.env.observation_history_stride == 2
    assert v2_ppo.runner.experiment_name == EXPERIMENT_NAME
    assert v2_ppo.runner.max_iterations == ITERATIONS
    assert len(DELAY_SEGMENTS) * SEGMENT_ITERATIONS == ITERATIONS
    assert v2_cfg.env.checkpoint_extra['recipe'] == RECIPE

    v2_cfg.env.nominal_identification = False
    apply_identification(v2_cfg, physical)
    assert v2_cfg.domain_rand.joint_5_armature_range == [0.17, 0.42]
    assert v2_cfg.domain_rand.joint_6_armature_range == [0.052, 0.14]
    assert v2_cfg.domain_rand.joint_11_armature_range == [0.17, 0.42]
    assert v2_cfg.domain_rand.joint_12_armature_range == [0.052, 0.14]
    assert v2_cfg.domain_rand.identified_friction_ranges['left_ankle_pitch_joint']['coulomb'] == [0.35, 0.75]
    assert v2_cfg.domain_rand.identified_friction_ranges['left_knee_pitch_joint']['viscous'] == [0.05, 1.5]
    assert v2_cfg.domain_rand.identified_friction_ranges['left_hip_pitch_joint']['coulomb'] == [0.45, 1.45]

    v2_eval_cfg, _ = stage1_v2_configs(physical, delay_curriculum=True)
    v2_eval_cfg.env.nominal_identification = True
    apply_identification(v2_eval_cfg, physical)
    assert v2_eval_cfg.domain_rand.joint_5_armature_range == [0.17428608, 0.17428608]
    assert v2_eval_cfg.domain_rand.identified_friction_ranges['left_ankle_pitch_joint']['coulomb'] == [0.5427, 0.5427]
    assert v2_eval_cfg.domain_rand.identified_friction_ranges['left_knee_pitch_joint']['viscous'] == [0.4, 0.4]
    assert v2_eval_cfg.domain_rand.identified_friction_ranges['left_hip_pitch_joint']['coulomb'] == [0.85, 0.85]
    print('[PASS] test_config_delta_gate_and_apply_identification')


def test_python_syntax_all_modified_files():
    targets = [
        ROOT / 'humanoid' / 'f1_ankle_limit.py',
        ROOT / 'humanoid' / 'f1_stage1_v2_spec.py',
        ROOT / 'humanoid' / 'envs' / 'f1' / 'f1_stage1_v2_100hz.py',
        ROOT / 'humanoid' / 'scripts' / 'train_stage1_v2_100hz.py',
        ROOT / 'humanoid' / 'scripts' / 'replay_stage2_q3.py',
    ]
    for path in targets:
        py_compile.compile(str(path), doraise=True)
    print(f'[PASS] test_python_syntax_all_modified_files ({len(targets)} files)')


def main():
    test_admission_and_identification_dr()
    test_swing_reference_geometry_and_symmetry()
    test_measured_pose_motor_margin_and_symmetry()
    test_ankle_pitch_soft_lower_reward()
    test_symmetric_velocity_progress_bonus()
    test_config_delta_gate_and_apply_identification()
    test_python_syntax_all_modified_files()
    print('ALL STAGE 1 V2 CPU TESTS PASSED.')


if __name__ == '__main__':
    main()
