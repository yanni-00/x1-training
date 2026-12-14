"""CPU verification suite for Track 1 (stage2_r14) and Track 2 (r18_ankle_safe)."""

import json
import math
import py_compile
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid.f1_contract import apply_identification, assert_training_admission  # noqa: E402
from humanoid.f1_stage2_r14_spec import (  # noqa: E402
    ACTION_DELAY_MS,
    DELIVERY_TAU_S,
    FEEDBACK_DELAY_MS,
    R18_SAFE_EXPERIMENT_NAME,
    R18_SAFE_ITERATIONS,
    R18_SAFE_RECIPE,
    STAGE2_R14_EXPERIMENT_NAME,
    STAGE2_R14_ITERATIONS,
    STAGE2_R14_RECIPE,
)


def _install_isaacgym_stub():
    import torch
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


def test_import_order_both_scripts():
    for mod in ('humanoid.f1_stage2_r14_spec',
                'humanoid.scripts.train_stage2_r14_100hz',
                'humanoid.scripts.train_r18_ankle_safe_100hz'):
        code = (
            f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
            f"import {mod}; "
            f"assert 'torch' not in sys.modules, '{mod} imported torch before isaacgym'"
        )
        proc = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
    print('[PASS] test_import_order_both_scripts')


def test_both_parents_verified_and_pass_jacobian_gate():
    import torch
    from humanoid.scripts.train_stage2_r14_100hz import PARENT_FILE as R14_REC, verify_r14_parent
    from humanoid.scripts.train_r18_ankle_safe_100hz import PARENT_FILE as R18_REC, verify_r18_parent
    from tools.check_policy_jacobian_gate import check_gates, evaluate_policy_jacobians

    r14_pt = ROOT / 'assets' / 'warm_start_stage2' / 'model_6000.pt'
    r18_pt = ROOT / 'assets' / 'warm_start_r18' / 'model_1500.pt'

    p14, _ = verify_r14_parent(r14_pt, json.loads(R14_REC.read_text(encoding='utf-8')))
    p18, _ = verify_r18_parent(r18_pt, json.loads(R18_REC.read_text(encoding='utf-8')))
    assert torch.load(str(p14), map_location='cpu')['iter'] == 6000
    assert torch.load(str(p18), map_location='cpu')['iter'] == 1500

    for label, pt in (('r14_6000', p14), ('r18_7500', p18)):
        m = evaluate_policy_jacobians(pt)
        ok, checks = check_gates(m)
        assert ok, f'{label} must PASS Jacobian gate: {checks}'
    print('[PASS] test_both_parents_verified_and_pass_jacobian_gate')


def test_track1_and_track2_configs_and_dr_isolation():
    _install_isaacgym_stub()
    from humanoid.envs.f1.f1_stage2_v2_100hz import stage2_v2_configs
    from humanoid.envs.f1.f1_stage2_r14_100hz import (
        assert_r18_ankle_safe_deltas,
        assert_stage2_r14_deltas,
        r18_ankle_safe_configs,
        stage2_r14_configs,
    )

    physical = assert_training_admission()

    # Track 1: stage2_r14 (full DR, yaw_hold=True, stand [2,3], [5,40]/[0,40] + 7ms)
    v2_1, _ = stage2_v2_configs(physical, iterations=STAGE2_R14_ITERATIONS)
    c1, p1 = stage2_r14_configs(physical)
    assert_stage2_r14_deltas(v2_1, c1, p1)
    assert c1.env.recipe == STAGE2_R14_RECIPE
    assert c1.env.nominal_identification is False
    assert c1.commands.yaw_hold is True and c1.commands.heading_command is False
    assert c1.commands.gait_time_range['stand'] == [2, 3]
    assert c1.domain_rand.lag_timesteps_range == list(ACTION_DELAY_MS)
    assert c1.domain_rand.dof_lag_timesteps_range == list(FEEDBACK_DELAY_MS)
    assert math.isclose(c1.domain_rand.delivery_tau_d, DELIVERY_TAU_S, rel_tol=1e-9)
    assert p1.runner.experiment_name == STAGE2_R14_EXPERIMENT_NAME
    assert p1.runner.max_iterations == STAGE2_R14_ITERATIONS == 2500

    apply_identification(c1)
    # Full DR width confirmed on knee viscous
    k1 = c1.domain_rand.identified_friction_ranges['left_knee_pitch_joint']['viscous']
    assert k1[0] < k1[1], f'Expected full DR range on Track 1, got {k1}'

    # Track 2: r18_ankle_safe (nominal physics, yaw_hold=False, stand [2,3], [5,40]/[0,40] + 7ms)
    v2_2, _ = stage2_v2_configs(physical, iterations=R18_SAFE_ITERATIONS)
    c2, p2 = r18_ankle_safe_configs(physical)
    assert_r18_ankle_safe_deltas(v2_2, c2, p2)
    assert c2.env.recipe == R18_SAFE_RECIPE
    assert c2.env.nominal_identification is True
    assert c2.commands.yaw_hold is False and c2.commands.heading_command is False
    assert c2.commands.gait_time_range['stand'] == [2, 3]
    assert c2.domain_rand.lag_timesteps_range == list(ACTION_DELAY_MS)
    assert c2.domain_rand.dof_lag_timesteps_range == list(FEEDBACK_DELAY_MS)
    assert math.isclose(c2.domain_rand.delivery_tau_d, DELIVERY_TAU_S, rel_tol=1e-9)
    assert p2.runner.experiment_name == R18_SAFE_EXPERIMENT_NAME
    assert p2.runner.max_iterations == R18_SAFE_ITERATIONS == 2000

    apply_identification(c2)
    # Zero DR width confirmed on knee viscous (nominal center only)
    k2 = c2.domain_rand.identified_friction_ranges['left_knee_pitch_joint']['viscous']
    assert math.isclose(k2[0], k2[1], rel_tol=1e-9), f'Expected nominal-only on Track 2, got {k2}'
    print(f'[PASS] test_track1_and_track2_configs_and_dr_isolation (Track1 knee_B={k1}, Track2 knee_B={k2})')


def test_syntax_compile():
    for path in (
        ROOT / 'humanoid' / 'f1_stage2_r14_spec.py',
        ROOT / 'humanoid' / 'envs' / 'f1' / 'f1_stage2_r14_100hz.py',
        ROOT / 'humanoid' / 'scripts' / 'train_stage2_r14_100hz.py',
        ROOT / 'humanoid' / 'scripts' / 'train_r18_ankle_safe_100hz.py',
        ROOT / 'humanoid' / 'scripts' / 'replay_stage2_q3.py',
    ):
        py_compile.compile(str(path), doraise=True)
    print('[PASS] test_syntax_compile')


if __name__ == '__main__':
    test_import_order_both_scripts()
    test_both_parents_verified_and_pass_jacobian_gate()
    test_track1_and_track2_configs_and_dr_isolation()
    test_syntax_compile()
    print('ALL R14 & R18 ANKLE-SAFE TESTS PASSED')
