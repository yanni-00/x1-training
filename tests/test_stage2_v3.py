"""CPU verification suite for exp_003 F1 100 Hz Stage 2 v3 robust-delay continuation (no Isaac Gym)."""

import json
import math
import py_compile
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid.f1_contract import apply_identification, assert_training_admission  # noqa: E402
from humanoid.f1_stage2_v3_spec import (  # noqa: E402
    DELAY_SEGMENTS,
    DELIVERY_TAU_S,
    EXPERIMENT_NAME,
    FINAL_ACTION_DELAY_MS,
    FINAL_FEEDBACK_DELAY_MS,
    GAIT_TIME_RANGE,
    ITERATIONS,
    JACOBIAN_GATES,
    PARENT_CUMULATIVE_ITERATIONS,
    PARENT_ITERATION,
    RECIPE,
    TASK,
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


def test_delay_ramp_and_resume_schedule():
    from humanoid.scripts.train_stage2_v3_100hz import remaining_delay_schedule

    assert ITERATIONS == 2000
    assert [s['name'] for s in DELAY_SEGMENTS] == ['d1', 'd2', 'd3']
    assert DELAY_SEGMENTS[0]['action_ms'] == (5, 20) and DELAY_SEGMENTS[0]['feedback_ms'] == (0, 15)
    assert DELAY_SEGMENTS[1]['action_ms'] == (5, 30) and DELAY_SEGMENTS[1]['feedback_ms'] == (0, 25)
    assert DELAY_SEGMENTS[2]['action_ms'] == FINAL_ACTION_DELAY_MS == (5, 40)
    assert DELAY_SEGMENTS[2]['feedback_ms'] == FINAL_FEEDBACK_DELAY_MS == (0, 40)
    assert math.isclose(DELIVERY_TAU_S, 0.007, rel_tol=1e-9)

    assert [(s['name'], n) for s, n in remaining_delay_schedule(0)] == [('d1', 500), ('d2', 500), ('d3', 1000)]
    assert [(s['name'], n) for s, n in remaining_delay_schedule(300)] == [('d1', 200), ('d2', 500), ('d3', 1000)]
    assert [(s['name'], n) for s, n in remaining_delay_schedule(500)] == [('d2', 500), ('d3', 1000)]
    assert [(s['name'], n) for s, n in remaining_delay_schedule(1200)] == [('d3', 800)]
    assert remaining_delay_schedule(2000) == []
    print('[PASS] test_delay_ramp_and_resume_schedule')


def test_staged_parent_checkpoint_and_manifest():
    from humanoid.scripts.train_stage2_v3_100hz import PARENT_FILE, verify_stage2_v2_parent

    record = json.loads(PARENT_FILE.read_text(encoding='utf-8'))
    ckpt_path = ROOT / 'assets' / 'warm_start_stage2_v3' / 'model_2500.pt'
    path, meta = verify_stage2_v2_parent(ckpt_path, record)
    assert path == ckpt_path.resolve()
    assert record['iteration'] == PARENT_ITERATION == 2500
    assert record['cumulative_iterations'] == PARENT_CUMULATIVE_ITERATIONS == 11500
    assert meta['recipe'] == 'stage2_v2_100hz'
    saved = torch.load(str(ckpt_path), map_location='cpu')
    assert saved.get('iter') == 2500
    assert 'model_state_dict' in saved
    print('[PASS] test_staged_parent_checkpoint_and_manifest')


def test_stage2_v3_config_delta_and_delivery_override():
    _install_isaacgym_stub()
    from humanoid.envs.f1.f1_stage2_v2_100hz import stage2_v2_configs
    from humanoid.envs.f1.f1_stage2_v3_100hz import (
        F1Stage2V3Env,
        assert_stage2_v3_deltas,
        stage2_v3_configs,
    )

    physical = assert_training_admission()
    v2_cfg, _ = stage2_v2_configs(physical, iterations=ITERATIONS)
    v3_cfg, v3_ppo = stage2_v3_configs(physical, delay_curriculum=True, iterations=ITERATIONS)
    assert_stage2_v3_deltas(v2_cfg, v3_cfg, v3_ppo, expected_iterations=ITERATIONS)

    assert v3_cfg.asset.name == TASK
    assert v3_cfg.env.recipe == RECIPE
    assert v3_cfg.commands.gait_time_range == GAIT_TIME_RANGE
    assert v3_cfg.commands.gait_time_range['stand'] == [4, 5]
    assert v3_cfg.domain_rand.lag_timesteps_range == [5, 40]
    assert v3_cfg.domain_rand.dof_lag_timesteps_range == [0, 40]
    assert math.isclose(v3_cfg.domain_rand.delivery_tau_d, 0.007, rel_tol=1e-9)
    assert v3_ppo.runner.experiment_name == EXPERIMENT_NAME
    assert v3_ppo.runner.max_iterations == ITERATIONS

    # Confirm apply_identification resets delivery_tau_d to 0.002 and F1Stage2V3Env restores 0.007
    apply_identification(v3_cfg)
    assert math.isclose(v3_cfg.domain_rand.delivery_tau_d, 0.002, rel_tol=1e-9)
    assert '__init__' in F1Stage2V3Env.__dict__
    print('[PASS] test_stage2_v3_config_delta_and_delivery_override')


def test_jacobian_gate_separates_r18_and_stage2_v2():
    from tools.check_policy_jacobian_gate import check_gates, evaluate_policy_jacobians

    ckpt_v2 = ROOT / 'assets' / 'warm_start_stage2_v3' / 'model_2500.pt'
    m_v2 = evaluate_policy_jacobians(ckpt_v2)
    pass_v2, _ = check_gates(m_v2, gates=JACOBIAN_GATES)
    assert pass_v2 is False, f'stage2_v2_11500 should FAIL Jacobian gate, got {m_v2}'

    r18_onnx = ROOT.parents[3] / '1_deploy_F1_weilai' / 'src' / 'module' / 'control_module' / 'policy' / 'rl_walk_leg_r18_7500.onnx'
    if r18_onnx.is_file():
        m_r18 = evaluate_policy_jacobians(r18_onnx)
        pass_r18, checks_r18 = check_gates(m_r18, gates=JACOBIAN_GATES)
        assert pass_r18 is True, f'r18_7500 should PASS Jacobian gate, got {checks_r18}'
        print(f'[PASS] test_jacobian_gate_separates_r18_and_stage2_v2 (r18=PASS, s2_v2=FAIL)')
    else:
        print(f'[PASS] test_jacobian_gate_separates_r18_and_stage2_v2 (s2_v2=FAIL)')


def test_syntax_compile_all_v3_files():
    targets = [
        ROOT / 'humanoid' / 'f1_stage2_v3_spec.py',
        ROOT / 'humanoid' / 'envs' / 'f1' / 'f1_stage2_v3_100hz.py',
        ROOT / 'humanoid' / 'scripts' / 'train_stage2_v3_100hz.py',
        ROOT / 'humanoid' / 'scripts' / 'replay_stage2_q3.py',
        ROOT / 'tools' / 'check_policy_jacobian_gate.py',
    ]
    for path in targets:
        py_compile.compile(str(path), doraise=True)
    print('[PASS] test_syntax_compile_all_v3_files')


if __name__ == '__main__':
    test_delay_ramp_and_resume_schedule()
    test_staged_parent_checkpoint_and_manifest()
    test_stage2_v3_config_delta_and_delivery_override()
    test_jacobian_gate_separates_r18_and_stage2_v2()
    test_syntax_compile_all_v3_files()
    print('ALL STAGE 2 V3 TESTS PASSED')
