"""CPU gates for the owner-specified r14 Stage 1 nominal wide-delay continuation."""

import copy
import hashlib
import json
from pathlib import Path
import py_compile
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from humanoid.f1_contract import apply_identification, assert_training_admission
from humanoid.f1_stage1_r14_safe_spec import PARENT_SHA256
from test_stage1_v3 import _install_isaacgym_stub


def test_import_order():
    for module in ('humanoid.f1_stage1_r14_safe_spec', 'humanoid.scripts.train_stage1_r14_safe_100hz'):
        code = 'import sys;sys.path.insert(0,%r);import %s;assert "torch" not in sys.modules' % (str(ROOT), module)
        p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr


def test_parent():
    from humanoid.scripts.train_stage1_r14_safe_100hz import PARENT_FILE, verify_r14_parent
    record = json.loads(PARENT_FILE.read_text(encoding='utf-8'))
    assert record['sha256'] == PARENT_SHA256 and record['iteration'] == 6000
    ckpt, meta = verify_r14_parent(ROOT / 'assets/warm_start_stage2/model_6000.pt', record)
    assert meta['source_task_id'] == 'TASK_20261130_115'
    import torch
    assert torch.load(str(ckpt), map_location='cpu')['iter'] == 6000


def test_config_delta_and_reject_mutation():
    _install_isaacgym_stub()
    from humanoid.envs.f1.f1_stage1_r14_safe_100hz import assert_stage1_r14_safe_deltas, stage1_r14_safe_configs
    from humanoid.envs.f1.f1_stage1_v2_100hz import stage1_v2_configs
    physical = assert_training_admission()
    before = hashlib.sha256((ROOT / 'configs/parameter_identification.json').read_bytes()).hexdigest()
    base, _ = stage1_v2_configs(physical, delay_curriculum=False)
    cfg, ppo = stage1_r14_safe_configs(physical)
    assert_stage1_r14_safe_deltas(base, cfg, ppo)
    for section, name, value in [('env', 'ankle_limit_enabled', True),
                                  ('commands', 'heading_command', False),
                                  ('rewards', 'forward_progress_bonus_scale', 1.0),
                                  ('domain_rand', 'lag_timesteps_range', [2, 12])]:
        changed = copy.deepcopy(cfg)
        setattr(getattr(changed, section), name, value)
        try:
            assert_stage1_r14_safe_deltas(base, changed, ppo)
        except ValueError:
            pass
        else:
            raise AssertionError('Spec mutation accepted: ' + name)
    assert before == hashlib.sha256((ROOT / 'configs/parameter_identification.json').read_bytes()).hexdigest()


def test_constructor_restores_lpf_and_nominal_physics():
    _install_isaacgym_stub()
    from humanoid.envs.f1.f1_stage1_v2_100hz import F1Stage1V2Env
    from humanoid.envs.f1.f1_stage1_r14_safe_100hz import (
        F1Stage1R14SafeEnv, assert_nominal_identification, stage1_r14_safe_configs,
    )
    physical = assert_training_admission()
    cfg, _ = stage1_r14_safe_configs(physical)

    def injected_init(self, actual_cfg, *args):
        self.cfg = actual_cfg
        apply_identification(actual_cfg)
        assert actual_cfg.domain_rand.delivery_tau_d == physical['delivery']['tau_s']

    # Exercise the inherited V3 constructor rather than just inspecting source text.
    with patch.object(F1Stage1V2Env, '__init__', injected_init):
        env = F1Stage1R14SafeEnv(cfg, None, None, 'cpu', True)
    assert env.cfg.domain_rand.delivery_tau_d == 0.007
    assert_nominal_identification(env.cfg, physical)
    assert cfg.domain_rand.identified_friction_ranges['left_knee_pitch_joint']['viscous'] == [0.4, 0.4]


def test_syntax():
    for rel in ('humanoid/f1_stage1_r14_safe_spec.py',
                'humanoid/envs/f1/f1_stage1_r14_safe_100hz.py',
                'humanoid/scripts/train_stage1_r14_safe_100hz.py',
                'humanoid/scripts/replay_stage2_q3.py'):
        py_compile.compile(str(ROOT / rel), doraise=True)


if __name__ == '__main__':
    for check in (test_import_order, test_parent, test_config_delta_and_reject_mutation,
                  test_constructor_restores_lpf_and_nominal_physics, test_syntax):
        check()
        print('[PASS] ' + check.__name__, flush=True)
    print('ALL STAGE1 R14 SAFE TESTS PASSED')
