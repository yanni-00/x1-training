"""CPU verification suite for exp_003 F1 100 Hz Route B Stage 2 (stage2_v3 from stage1_v3)."""

import hashlib
import json
import math
import py_compile
import subprocess
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid.f1_contract import assert_training_admission  # noqa: E402
from humanoid.f1_stage2_v3_spec import (  # noqa: E402
    DELIVERY_TAU_S,
    FINAL_ACTION_DELAY_MS,
    FINAL_FEEDBACK_DELAY_MS,
    RECIPE,
    ROUTE_B_EXPERIMENT_NAME,
    ROUTE_B_ITERATIONS,
    ROUTE_B_PARENT_CUMULATIVE_ITERATIONS,
    ROUTE_B_PARENT_ITERATION,
    ROUTE_B_PARENT_RECIPE,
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


def test_import_preserves_isaacgym_order():
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
        "import humanoid.scripts.train_stage2_v3_route_b_100hz; "
        "assert 'torch' not in sys.modules, 'torch imported before isaacgym'"
    )
    proc = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    print('[PASS] test_import_preserves_isaacgym_order')


def test_route_b_stage2_configs_and_delta_gate():
    _install_isaacgym_stub()
    from humanoid.envs.f1.f1_stage2_v2_100hz import stage2_v2_configs
    from humanoid.envs.f1.f1_stage2_v3_100hz import (
        assert_stage2_v3_deltas,
        stage2_v3_route_b_configs,
    )

    physical = assert_training_admission()
    v2_cfg, _ = stage2_v2_configs(physical, iterations=ROUTE_B_ITERATIONS)
    cfg, ppo = stage2_v3_route_b_configs(physical, iterations=ROUTE_B_ITERATIONS)
    assert_stage2_v3_deltas(
        v2_cfg, cfg, ppo,
        expected_iterations=ROUTE_B_ITERATIONS,
        expected_experiment_name=ROUTE_B_EXPERIMENT_NAME,
    )
    assert cfg.asset.name == TASK
    assert cfg.env.recipe == RECIPE
    assert cfg.env.checkpoint_extra['init'] == 'warm_start_stage1_v3_9000'
    assert cfg.env.checkpoint_extra['delay_curriculum'] is False
    assert cfg.env.checkpoint_extra['parent_iteration'] == ROUTE_B_PARENT_ITERATION == 3000
    assert cfg.env.checkpoint_extra['parent_cumulative_iterations'] == ROUTE_B_PARENT_CUMULATIVE_ITERATIONS == 9000
    assert cfg.env.checkpoint_extra['cumulative_updates'] == 11500
    assert cfg.commands.gait_time_range['stand'] == [4, 5]
    assert cfg.domain_rand.lag_timesteps_range == list(FINAL_ACTION_DELAY_MS)
    assert cfg.domain_rand.dof_lag_timesteps_range == list(FINAL_FEEDBACK_DELAY_MS)
    assert math.isclose(cfg.domain_rand.delivery_tau_d, DELIVERY_TAU_S, rel_tol=1e-9)
    assert ppo.runner.experiment_name == ROUTE_B_EXPERIMENT_NAME
    assert ppo.runner.max_iterations == ROUTE_B_ITERATIONS == 2500
    print('[PASS] test_route_b_stage2_configs_and_delta_gate')


def test_parent_verification_both_sidecar_and_gm_raw_pt():
    from humanoid.scripts.train_stage2_v3_route_b_100hz import IDENT_FILE, verify_stage1_v3_parent

    ident_sha = hashlib.sha256(IDENT_FILE.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as td:
        pt = Path(td) / 'model_3000.pt'
        pt.write_bytes(b'dummy-stage1-v3-bytes')
        digest = hashlib.sha256(pt.read_bytes()).hexdigest()

        # 1. Raw GM download without sidecar fails unless --parent-source-task is given
        try:
            verify_stage1_v3_parent(pt)
            raise AssertionError('Expected failure when sidecar & source_task are both missing')
        except ValueError:
            pass

        # 2. Raw GM download WITH --parent-source-task + --parent-sha256 succeeds
        p, d, info = verify_stage1_v3_parent(pt, expected_sha256=digest, parent_source_task='TASK_20261210_345')
        assert p == pt.resolve() and d == digest
        assert info['sidecar_verified'] is False and info['source_task'] == 'TASK_20261210_345'

        # 3. With valid .f1.json sidecar succeeds without needing --parent-source-task
        sidecar = Path(str(pt) + '.f1.json')
        sidecar.write_text(json.dumps({
            'checkpoint_sha256': digest,
            'task': 'f1_walk_stage1',
            'recipe': ROUTE_B_PARENT_RECIPE,
            'iteration': 3000,
            'identification_sha256': ident_sha,
            'delivery_tau_s_override': 0.007,
            'final_delay_action_ms': [5, 40],
            'final_delay_feedback_ms': [0, 40],
        }), encoding='utf-8')
        p2, d2, info2 = verify_stage1_v3_parent(pt)
        assert p2 == pt.resolve() and d2 == digest and info2['sidecar_verified'] is True

        # 4. Wrong recipe in sidecar (e.g. stage1_v2 instead of stage1_v3) MUST fail!
        sidecar.write_text(json.dumps({
            'checkpoint_sha256': digest,
            'task': 'f1_walk_stage1',
            'recipe': 'stage1_v2_100hz',
            'iteration': 3000,
            'identification_sha256': ident_sha,
            'delivery_tau_s_override': 0.007,
            'final_delay_action_ms': [5, 40],
            'final_delay_feedback_ms': [0, 40],
        }), encoding='utf-8')
        try:
            verify_stage1_v3_parent(pt)
            raise AssertionError('Expected failure for stage1_v2 parent recipe')
        except ValueError:
            pass
    print('[PASS] test_parent_verification_both_sidecar_and_gm_raw_pt')


def test_syntax_compile():
    py_compile.compile(str(ROOT / 'humanoid' / 'scripts' / 'train_stage2_v3_route_b_100hz.py'), doraise=True)
    py_compile.compile(str(ROOT / 'humanoid' / 'envs' / 'f1' / 'f1_stage2_v3_100hz.py'), doraise=True)
    print('[PASS] test_syntax_compile')


if __name__ == '__main__':
    test_import_preserves_isaacgym_order()
    test_route_b_stage2_configs_and_delta_gate()
    test_parent_verification_both_sidecar_and_gm_raw_pt()
    test_syntax_compile()
    print('ALL ROUTE B STAGE 2 TESTS PASSED')
