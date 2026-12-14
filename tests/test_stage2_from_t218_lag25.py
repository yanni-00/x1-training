"""Regression gate: server/GM comparison changes no training parameter except delay bounds."""
import copy
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]


def test_import_order():
    for module in ('humanoid.f1_stage2_from_t218_lag25_spec',
                   'humanoid.scripts.train_stage2_from_t218_lag25_100hz'):
        p = subprocess.run([sys.executable, '-c',
            'import sys;sys.path.insert(0,%r);import %s;assert "torch" not in sys.modules' % (str(ROOT), module)],
            capture_output=True, text=True)
        assert p.returncode == 0, p.stderr


def test_single_variable_deltas():
    from test_stage1_v3 import _install_isaacgym_stub
    _install_isaacgym_stub()
    from humanoid.f1_contract import assert_training_admission
    from humanoid.envs.f1.f1_stage2_from_t218_100hz import stage2_from_t218_configs
    from humanoid.envs.f1.f1_stage2_from_t218_lag25_100hz import (
        assert_lag25_deltas, stage2_from_t218_lag25_configs,
    )
    physical = assert_training_admission()
    cfg, ppo = stage2_from_t218_lag25_configs(physical)
    print('lag25 delta=' + str(assert_lag25_deltas(physical, cfg, ppo)))
    assert ppo.runner.max_iterations == 2000 and ppo.seed == 5
    assert cfg.env.num_envs == 4096 and cfg.domain_rand.delivery_tau_d == 0.007
    assert cfg.domain_rand.lag_timesteps_range == [5, 25]
    assert cfg.domain_rand.dof_lag_timesteps_range == [0, 25]
    base, _ = stage2_from_t218_configs(physical)
    assert base.domain_rand.lag_timesteps_range == [5, 30]
    bad = copy.deepcopy(cfg)
    bad.control.damping['ankle_pitch_joint'] += 1
    try:
        assert_lag25_deltas(physical, bad, ppo)
    except ValueError:
        pass
    else:
        raise AssertionError('An extra damping change was accepted')


if __name__ == '__main__':
    for f in (test_import_order, test_single_variable_deltas):
        f()
        print('[PASS] ' + f.__name__, flush=True)
