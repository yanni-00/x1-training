"""T218 parent, latest 30 ms override, import-order and gm-run path regressions."""
import copy
import hashlib
import json
import os
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]


def test_import_order():
    for module in ('humanoid.f1_stage2_from_t218_spec', 'humanoid.scripts.train_stage2_from_t218_100hz'):
        p = subprocess.run([sys.executable, '-c', 'import sys;sys.path.insert(0,%r);import %s;assert "torch" not in sys.modules' % (str(ROOT), module)], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr


def test_parent_and_paths_from_foreign_cwd():
    from humanoid.scripts.train_stage2_from_t218_100hz import PARENT_FILE, resolve_checkpoint_path, verify_t218_parent
    record = json.loads(PARENT_FILE.read_text(encoding='utf-8'))
    relative = 'assets/warm_start_t218/model_1500.pt'
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory(dir=str(ROOT), prefix='test-cwd-') as temp:
        try:
            os.chdir(temp)
            path, meta = verify_t218_parent(relative, record)
            assert path == (ROOT / relative).resolve()
            assert resolve_checkpoint_path(relative) == path
        finally:
            os.chdir(cwd)
    assert meta['recipe'] == 'stage1_r14_midlag_100hz' and meta['iteration'] == 1500
    assert record['source_task_id'] == 'TASK_20261211_218' and record['cumulative_iterations'] == 7500
    import torch
    saved = torch.load(str(path), map_location='cpu')
    assert saved['iter'] == 1500 and 'model_state_dict' in saved
    bad = copy.deepcopy(record)
    bad['sidecar']['recipe'] = 'wrong_parent'
    try:
        verify_t218_parent(relative, bad)
    except ValueError:
        pass
    else:
        raise AssertionError('Parent sidecar mismatch accepted')


def test_exact_config_deltas():
    from test_stage1_v3 import _install_isaacgym_stub
    _install_isaacgym_stub()
    from humanoid.f1_contract import assert_training_admission
    from humanoid.envs.f1.f1_r14_hedge_100hz import hedge_configs
    from humanoid.envs.f1.f1_stage2_from_t218_100hz import stage2_from_t218_configs, assert_stage2_from_t218_deltas
    physical = assert_training_admission()
    f = ROOT / 'configs/parameter_identification.json'
    before = hashlib.sha256(f.read_bytes()).hexdigest()
    cfg, ppo = stage2_from_t218_configs(physical)
    print('declared delta=' + str(assert_stage2_from_t218_deltas(physical, cfg, ppo)))
    assert cfg.domain_rand.lag_timesteps_range == [5, 30]
    assert cfg.domain_rand.dof_lag_timesteps_range == [0, 30]
    assert ppo.runner.max_iterations == 2000
    assert cfg.rewards.lateral_progress_bonus_scale == 0.6
    bad = copy.deepcopy(cfg)
    bad.domain_rand.lag_timesteps_range = [5, 40]
    try:
        assert_stage2_from_t218_deltas(physical, bad, ppo)
    except ValueError:
        pass
    else:
        raise AssertionError('Superseded 40 ms range accepted')
    base, _ = hedge_configs(physical, 'B')
    assert base.rewards.lateral_progress_bonus_scale == 1.0
    assert base.domain_rand.lag_timesteps_range == [5, 40]
    assert before == hashlib.sha256(f.read_bytes()).hexdigest()


def test_post_identification_lpf_and_nominal_ranges():
    from test_stage1_v3 import _install_isaacgym_stub
    _install_isaacgym_stub()
    from humanoid.f1_contract import assert_training_admission, apply_identification
    from humanoid.envs.f1.f1_stage1_v2_100hz import F1Stage1V2Env
    from humanoid.envs.f1.f1_stage1_r14_safe_100hz import assert_nominal_identification
    from humanoid.envs.f1.f1_stage2_from_t218_100hz import F1Stage2FromT218Env, stage2_from_t218_configs
    physical = assert_training_admission()
    cfg, _ = stage2_from_t218_configs(physical)
    def init(self, cfg, *args):
        self.cfg = cfg
        apply_identification(cfg)
    with patch.object(F1Stage1V2Env, '__init__', init):
        env = F1Stage2FromT218Env(cfg, None, None, 'cpu', True)
    assert_nominal_identification(env.cfg, physical, delivery_tau_s=0.007)
    assert env.cfg.domain_rand.lag_timesteps_range == [5, 30]


def test_syntax():
    for p in ('humanoid/f1_stage2_from_t218_spec.py', 'humanoid/envs/f1/f1_stage2_from_t218_100hz.py',
              'humanoid/scripts/train_stage2_from_t218_100hz.py', 'humanoid/scripts/replay_stage2_q3.py'):
        py_compile.compile(str(ROOT / p), doraise=True)


if __name__ == '__main__':
    for f in (test_import_order, test_parent_and_paths_from_foreign_cwd, test_exact_config_deltas,
              test_post_identification_lpf_and_nominal_ranges, test_syntax):
        f()
        print('[PASS] ' + f.__name__, flush=True)
