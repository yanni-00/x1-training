"""CPU verification suite for exp_003 F1 100 Hz Stage 1 v3 robust-delay base (Route B)."""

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
from humanoid.f1_stage1_v3_spec import (  # noqa: E402
    DELAY_SEGMENTS,
    DELIVERY_TAU_S,
    EXPERIMENT_NAME,
    FINAL_ACTION_DELAY_MS,
    FINAL_FEEDBACK_DELAY_MS,
    ITERATIONS,
    PARENT_ITERATION,
    RECIPE,
    TASK,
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


def test_spec_import_preserves_isaacgym_order():
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
        "import humanoid.f1_stage1_v3_spec; "
        "import humanoid.scripts.train_stage1_v3_100hz; "
        "assert 'torch' not in sys.modules, 'torch imported before isaacgym'"
    )
    proc = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    print('[PASS] test_spec_import_preserves_isaacgym_order')


def test_delay_curriculum_and_resume_schedule():
    from humanoid.scripts.train_stage1_v3_100hz import remaining_delay_schedule

    assert ITERATIONS == 3000
    assert [s['name'] for s in DELAY_SEGMENTS] == ['s1', 's2', 's3', 's4']
    assert DELAY_SEGMENTS[0]['action_ms'] == (5, 15) and DELAY_SEGMENTS[0]['feedback_ms'] == (0, 10)
    assert DELAY_SEGMENTS[1]['action_ms'] == (5, 25) and DELAY_SEGMENTS[1]['feedback_ms'] == (0, 20)
    assert DELAY_SEGMENTS[2]['action_ms'] == (5, 35) and DELAY_SEGMENTS[2]['feedback_ms'] == (0, 30)
    assert DELAY_SEGMENTS[3]['action_ms'] == FINAL_ACTION_DELAY_MS == (5, 40)
    assert DELAY_SEGMENTS[3]['feedback_ms'] == FINAL_FEEDBACK_DELAY_MS == (0, 40)
    assert math.isclose(DELIVERY_TAU_S, 0.007, rel_tol=1e-9)

    assert [(s['name'], n) for s, n in remaining_delay_schedule(0)] == [
        ('s1', 750), ('s2', 750), ('s3', 750), ('s4', 750)
    ]
    assert [(s['name'], n) for s, n in remaining_delay_schedule(1000)] == [
        ('s2', 500), ('s3', 750), ('s4', 750)
    ]
    assert remaining_delay_schedule(3000) == []
    print('[PASS] test_delay_curriculum_and_resume_schedule')


def test_r11_parent_checkpoint_verified():
    import torch
    from humanoid.scripts.train_stage1_v3_100hz import PARENT_FILE, verify_r11_parent

    record = json.loads(PARENT_FILE.read_text(encoding='utf-8'))
    ckpt = ROOT / 'assets' / 'warm_start' / 'model_6000.pt'
    path, meta = verify_r11_parent(ckpt, record)
    assert path == ckpt.resolve()
    assert record['iteration'] == PARENT_ITERATION == 6000
    assert meta['iteration'] == 6000
    saved = torch.load(str(ckpt), map_location='cpu')
    assert saved.get('iter') == 6000
    assert 'model_state_dict' in saved
    print('[PASS] test_r11_parent_checkpoint_verified')


def test_stage1_v3_config_delta_and_delivery_override():
    _install_isaacgym_stub()
    from humanoid.envs.f1.f1_stage1_v2_100hz import stage1_v2_configs
    from humanoid.envs.f1.f1_stage1_v3_100hz import (
        F1Stage1V3Env,
        assert_stage1_v3_deltas,
        stage1_v3_configs,
    )

    physical = assert_training_admission()
    v2_cfg, _ = stage1_v2_configs(physical, init_mode='warm_start_r11', segment_iterations=750)
    v3_cfg, v3_ppo = stage1_v3_configs(physical, delay_curriculum=True, iterations=ITERATIONS)
    assert_stage1_v3_deltas(v2_cfg, v3_cfg, v3_ppo, expected_iterations=ITERATIONS)

    assert v3_cfg.asset.name == TASK
    assert v3_cfg.env.recipe == RECIPE
    assert v3_cfg.commands.heading_command is True
    assert v3_cfg.commands.yaw_hold is False
    assert list(v3_cfg.commands.ranges.lin_vel_x) == [-0.4, 1.2]
    assert v3_cfg.domain_rand.lag_timesteps_range == [5, 40]
    assert v3_cfg.domain_rand.dof_lag_timesteps_range == [0, 40]
    assert math.isclose(v3_cfg.domain_rand.delivery_tau_d, 0.007, rel_tol=1e-9)
    assert v3_ppo.runner.experiment_name == EXPERIMENT_NAME
    assert v3_ppo.runner.max_iterations == ITERATIONS

    apply_identification(v3_cfg)
    assert math.isclose(v3_cfg.domain_rand.delivery_tau_d, 0.002, rel_tol=1e-9)
    assert '__init__' in F1Stage1V3Env.__dict__
    print('[PASS] test_stage1_v3_config_delta_and_delivery_override')


def test_syntax_compile_all_v3_files():
    targets = [
        ROOT / 'humanoid' / 'f1_stage1_v3_spec.py',
        ROOT / 'humanoid' / 'envs' / 'f1' / 'f1_stage1_v3_100hz.py',
        ROOT / 'humanoid' / 'scripts' / 'train_stage1_v3_100hz.py',
        ROOT / 'humanoid' / 'scripts' / 'replay_stage2_q3.py',
    ]
    for path in targets:
        py_compile.compile(str(path), doraise=True)
    print('[PASS] test_syntax_compile_all_v3_files')


if __name__ == '__main__':
    test_spec_import_preserves_isaacgym_order()
    test_delay_curriculum_and_resume_schedule()
    test_r11_parent_checkpoint_verified()
    test_stage1_v3_config_delta_and_delivery_override()
    test_syntax_compile_all_v3_files()
    print('ALL STAGE 1 V3 TESTS PASSED')
