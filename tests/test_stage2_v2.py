"""CPU verification suite for exp_003 F1 100 Hz Stage 2 v2 low-lift continuation (no Isaac Gym)."""

import json
import math
import py_compile
import subprocess
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid.f1_contract import assert_training_admission  # noqa: E402
from humanoid.f1_stage2_v2_spec import (  # noqa: E402
    ANKLE_MOTOR_MARGIN_THRESHOLD_RAD,
    ANKLE_MOTOR_MARGIN_WEIGHT,
    ANKLE_PITCH_SOFT_LOWER_RAD,
    ANKLE_PITCH_SOFT_LOWER_WEIGHT,
    CYCLE_TIME_S,
    EXPERIMENT_NAME,
    FORWARD_PROGRESS_BONUS_SCALE,
    FORWARD_TURN_PROGRESS_BONUS_SCALE,
    FORWARD_VX_RANGE,
    GAIT_MODES,
    GAIT_TIME_RANGE,
    HEADING_COMMAND,
    ITERATIONS,
    LATERAL_PROGRESS_BONUS_SCALE,
    LATERAL_SWING_DIRECTION_WEIGHT,
    PARENT_CUMULATIVE_ITERATIONS,
    PARENT_ITERATION,
    RECIPE,
    TARGET_FEET_HEIGHT,
    TARGET_FEET_HEIGHT_MAX,
    TASK,
    YAW_HOLD,
    YAW_HOLD_CLIP,
    YAW_HOLD_GAIN,
    YAW_HOLD_TURN_THRESHOLD,
    compute_stand_command_mask,
    compute_yaw_hold_command,
    stage2_velocity_progress_bonus,
    wrap_to_pi_torch,
)


def _install_isaacgym_stub():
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


def test_yaw_hold_and_raw_stand_gate():
    # 1. Angle wrapping across +/-pi seam
    wrapped = wrap_to_pi_torch(torch.tensor([math.pi + 0.2, -math.pi - 0.2, 0.0]))
    assert torch.allclose(wrapped, torch.tensor([-math.pi + 0.2, math.pi - 0.2, 0.0]), atol=1e-6)

    # 2. Stand mask must use raw_yaw_cmd even when yaw_hold injects 0.25 into commands[:,2]
    commands = torch.tensor([
        [0.0, 0.0, 0.25],   # standing with strong yaw_hold injection
        [0.0, 0.0, 0.40],   # actual rotate
        [0.3, 0.0, 0.20],   # forward with yaw_hold injection
        [0.0, 0.2, -0.25],  # lateral with yaw_hold injection
    ])
    raw_yaw = torch.tensor([0.0, 0.40, 0.0, 0.0])
    stand = compute_stand_command_mask(commands, raw_yaw, threshold=0.05, yaw_hold=True)
    assert stand.tolist() == [True, False, False, False], stand

    # With yaw_hold=False, injected commands[:,2]=0.25 would be seen directly as non-stand
    stand_off = compute_stand_command_mask(commands, raw_yaw, threshold=0.05, yaw_hold=False)
    assert stand_off.tolist() == [False, False, False, False], stand_off

    # 3. yaw_hold correction, clip, turning passthrough, and edge recentering
    raw_cmd = torch.tensor([0.0, 0.0, 0.50, 0.0])
    anchor = torch.tensor([0.0, 0.0, 0.0, 0.0])
    yaw_now = torch.tensor([0.10, -0.80, 0.70, 1.20])
    prev_turning = torch.tensor([False, False, False, True])  # env 3 just finished turning!
    wz, new_anchor, new_turning = compute_yaw_hold_command(
        raw_cmd, anchor, yaw_now, prev_turning,
        gain=YAW_HOLD_GAIN, clip_val=YAW_HOLD_CLIP, turn_threshold=YAW_HOLD_TURN_THRESHOLD,
    )
    assert math.isclose(wz[0].item(), -0.10, abs_tol=1e-6)
    assert math.isclose(wz[1].item(), 0.25, abs_tol=1e-6)   # clipped at +0.25
    assert math.isclose(wz[2].item(), 0.50, abs_tol=1e-6)   # turning passthrough
    assert math.isclose(new_anchor[3].item(), 1.20, abs_tol=1e-6)  # edge recentered!
    assert math.isclose(wz[3].item(), 0.0, abs_tol=1e-6)    # no pullback after turn
    assert new_turning.tolist() == [False, False, True, False]
    print('[PASS] test_yaw_hold_and_raw_stand_gate')


def test_stage2_velocity_progress_bonus_raw_yaw_gating():
    # Pure forward (0.3) and pure lateral (+/-0.3) even when yaw_hold injects wz=0.25!
    commands = torch.tensor([
        [0.3, 0.0, 0.25],    # pure forward + yaw_hold injection -> should get fwd=1.0
        [0.0, 0.3, -0.25],   # pure lateral + yaw_hold injection -> should get lat=0.6
        [0.0, -0.3, 0.20],   # opposite lateral -> exact mirror value 0.6
        [0.3, 0.0, 0.40],    # real forward+turn -> should get 0.5
        [0.0, 0.0, 0.25],    # stand with yaw_hold injection -> 0.0
    ])
    raw_yaw = torch.tensor([0.0, 0.0, 0.0, 0.40, 0.0])
    vel = torch.tensor([
        [0.3, 0.0, 0.0],
        [0.0, 0.3, 0.0],
        [0.0, -0.3, 0.0],
        [0.3, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ])
    bonus = stage2_velocity_progress_bonus(commands, raw_yaw, vel, yaw_hold=True)
    expected = torch.tensor([
        FORWARD_PROGRESS_BONUS_SCALE,
        LATERAL_PROGRESS_BONUS_SCALE,
        LATERAL_PROGRESS_BONUS_SCALE,
        FORWARD_TURN_PROGRESS_BONUS_SCALE,
        0.0,
    ])
    assert torch.allclose(bonus, expected, atol=1e-6), (bonus, expected)
    print('[PASS] test_stage2_velocity_progress_bonus_raw_yaw_gating')


def test_staged_parent_checkpoint_and_manifest():
    from humanoid.scripts.train_stage2_v2_100hz import PARENT_FILE, verify_stage1_v2_parent

    record = json.loads(PARENT_FILE.read_text(encoding='utf-8'))
    ckpt_path = ROOT / 'assets' / 'warm_start_stage2_v2' / 'model_3000.pt'
    path, meta = verify_stage1_v2_parent(ckpt_path, record)
    assert path == ckpt_path.resolve()
    assert record['iteration'] == PARENT_ITERATION
    assert record['cumulative_iterations'] == PARENT_CUMULATIVE_ITERATIONS
    assert meta['iteration'] == 3000
    assert meta['recipe'] == 'stage1_v2_100hz'
    saved = torch.load(str(ckpt_path), map_location='cpu')
    assert saved.get('iter') == 3000
    assert 'model_state_dict' in saved
    print('[PASS] test_staged_parent_checkpoint_and_manifest')


def test_stage2_v2_config_delta_and_mro():
    _install_isaacgym_stub()
    from humanoid.envs.f1.f1_stage1_v2_100hz import stage1_v2_configs
    from humanoid.envs.f1.f1_stage2_v2_100hz import (
        F1Stage2V2Env,
        assert_stage2_v2_deltas,
        stage2_v2_configs,
    )

    physical = assert_training_admission()
    v1_cfg, _ = stage1_v2_configs(physical)
    v2_cfg, v2_ppo = stage2_v2_configs(physical)
    assert_stage2_v2_deltas(v1_cfg, v2_cfg, v2_ppo, expected_iterations=ITERATIONS)

    assert v2_cfg.asset.name == TASK
    assert v2_cfg.env.stage2_warm_start is True
    assert v2_cfg.env.recipe == RECIPE
    assert v2_cfg.env.ankle_limit_enabled is False
    assert v2_cfg.env.observation_history_stride == 2
    assert v2_cfg.control.decimation == 10
    assert v2_cfg.commands.heading_command is HEADING_COMMAND
    assert v2_cfg.commands.yaw_hold is YAW_HOLD
    assert v2_cfg.commands.yaw_hold_gain == YAW_HOLD_GAIN
    assert v2_cfg.commands.yaw_hold_clip == YAW_HOLD_CLIP
    assert list(v2_cfg.commands.gait) == list(GAIT_MODES)
    assert v2_cfg.commands.gait_time_range == GAIT_TIME_RANGE
    assert list(v2_cfg.commands.ranges.lin_vel_x) == list(FORWARD_VX_RANGE)
    assert (v2_cfg.rewards.target_feet_height, v2_cfg.rewards.target_feet_height_max) == (
        TARGET_FEET_HEIGHT, TARGET_FEET_HEIGHT_MAX
    )
    assert v2_cfg.rewards.cycle_time == CYCLE_TIME_S
    assert v2_cfg.rewards.scales.lateral_swing_direction == LATERAL_SWING_DIRECTION_WEIGHT == 0.0
    assert v2_cfg.rewards.forward_progress_bonus_scale == FORWARD_PROGRESS_BONUS_SCALE == 1.0
    assert v2_cfg.rewards.lateral_progress_bonus_scale == LATERAL_PROGRESS_BONUS_SCALE == 0.6
    assert v2_cfg.rewards.forward_turn_progress_bonus_scale == FORWARD_TURN_PROGRESS_BONUS_SCALE == 0.5
    assert v2_cfg.rewards.ankle_pitch_soft_lower_rad == ANKLE_PITCH_SOFT_LOWER_RAD == -0.38
    assert v2_cfg.rewards.scales.ankle_pitch_soft_lower == ANKLE_PITCH_SOFT_LOWER_WEIGHT == -1.0
    assert v2_cfg.rewards.ankle_motor_margin_threshold_rad == ANKLE_MOTOR_MARGIN_THRESHOLD_RAD == 0.35
    assert v2_cfg.rewards.scales.ankle_motor_margin == ANKLE_MOTOR_MARGIN_WEIGHT == -1.0
    assert v2_cfg.domain_rand.lag_timesteps_range == [2, 12]
    assert v2_cfg.domain_rand.dof_lag_timesteps_range == [0, 10]
    assert v2_ppo.runner.experiment_name == EXPERIMENT_NAME
    assert v2_ppo.runner.max_iterations == ITERATIONS

    # Verify MRO: all 7 stand gates + yaw_hold + ankle penalties + progress bonus resolve on F1Stage2V2Env
    for method in (
        '_get_stand_command',
        '_get_phase',
        '_resample_commands',
        'reset_idx',
        '_post_physics_step_callback',
        '_forward_progress_bonus',
        '_reward_default_joint_pos',
        '_reward_ref_joint_pos',
        '_reward_feet_air_time',
        '_reward_feet_contact_number',
        '_reward_tracking_lin_vel',
        '_reward_tracking_ang_vel',
        '_reward_stand_still',
    ):
        assert method in F1Stage2V2Env.__dict__, f'Expected {method} defined on F1Stage2V2Env'
    assert hasattr(F1Stage2V2Env, '_reward_ankle_pitch_soft_lower')
    assert hasattr(F1Stage2V2Env, '_reward_ankle_motor_margin')
    print('[PASS] test_stage2_v2_config_delta_and_mro')


def test_spec_import_preserves_isaacgym_order():
    # A fresh process catches torch imports hidden by this suite's own torch import.
    result = subprocess.run(
        [sys.executable, '-c',
         "import sys; import humanoid.f1_stage2_v2_spec; "
         "assert 'torch' not in sys.modules, 'torch loaded before isaacgym'"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    print('[PASS] test_spec_import_preserves_isaacgym_order')


def test_syntax_compile_all_new_and_edited_files():
    targets = [
        ROOT / 'humanoid' / 'f1_stage2_v2_spec.py',
        ROOT / 'humanoid' / 'envs' / 'f1' / 'f1_stage2_v2_100hz.py',
        ROOT / 'humanoid' / 'scripts' / 'train_stage2_v2_100hz.py',
        ROOT / 'humanoid' / 'scripts' / 'replay_stage2_q3.py',
    ]
    for path in targets:
        py_compile.compile(str(path), doraise=True)
    print('[PASS] test_syntax_compile_all_new_and_edited_files')


if __name__ == '__main__':
    test_spec_import_preserves_isaacgym_order()
    test_yaw_hold_and_raw_stand_gate()
    test_stage2_velocity_progress_bonus_raw_yaw_gating()
    test_staged_parent_checkpoint_and_manifest()
    test_stage2_v2_config_delta_and_mro()
    test_syntax_compile_all_new_and_edited_files()
    print('ALL STAGE 2 V2 TESTS PASSED')
