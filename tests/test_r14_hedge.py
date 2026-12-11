"""A/B delta, import-order and effective post-identification physics gates."""
import copy
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]


def test_import_order():
    for m in ('humanoid.f1_r14_hedge_spec', 'humanoid.scripts.train_r14_hedge_100hz',
              'humanoid.scripts.train_stage1_r14_midlag_100hz',
              'humanoid.scripts.train_stage2_r14_nominal_mild_100hz'):
        p = subprocess.run([sys.executable, '-c',
                           'import sys;sys.path.insert(0,%r);import %s;assert "torch" not in sys.modules' % (str(ROOT), m)],
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr


def test_deltas_and_isolation():
    from test_stage1_v3 import _install_isaacgym_stub
    _install_isaacgym_stub()
    from humanoid.f1_contract import assert_training_admission
    from humanoid.envs.f1.f1_r14_hedge_100hz import hedge_configs, assert_hedge_deltas
    from humanoid.envs.f1.f1_stage1_r14_safe_100hz import stage1_r14_safe_configs
    p = assert_training_admission()
    for track in ('A', 'B'):
        cfg, ppo = hedge_configs(p, track)
        print(track + ' delta=' + json.dumps(assert_hedge_deltas(p, track, cfg, ppo)))
        bad = copy.deepcopy(cfg)
        bad.rewards.lateral_progress_bonus_scale = 0.6
        try:
            assert_hedge_deltas(p, track, bad, ppo)
        except ValueError:
            pass
        else:
            raise AssertionError('Undeclared lateral bonus reduction accepted')
    cfg, _ = stage1_r14_safe_configs(p)
    assert cfg.domain_rand.delivery_tau_d == 0.007
    assert cfg.rewards.scales.ankle_pitch_soft_lower == -1.0
    assert cfg.commands.ranges.lin_vel_x == [-0.4, 1.2]


def test_effective_constructors():
    from test_stage1_v3 import _install_isaacgym_stub
    _install_isaacgym_stub()
    from humanoid.f1_contract import apply_identification, assert_training_admission
    from humanoid.envs.f1.f1_stage1_v2_100hz import F1Stage1V2Env
    from humanoid.envs.f1.f1_stage1_r14_safe_100hz import assert_nominal_identification
    from humanoid.envs.f1.f1_r14_hedge_100hz import (
        F1Stage1R14MidlagEnv, F1Stage2R14NominalMildEnv, hedge_configs,
    )
    p = assert_training_admission()
    def init(self, cfg, *args):
        self.cfg = cfg
        apply_identification(cfg)
    for track, cls, tau in [('A', F1Stage1R14MidlagEnv, 0.005), ('B', F1Stage2R14NominalMildEnv, 0.007)]:
        cfg, _ = hedge_configs(p, track)
        with patch.object(F1Stage1V2Env, '__init__', init):
            env = cls(cfg, None, None, 'cpu', True)
        assert_nominal_identification(env.cfg, p, delivery_tau_s=tau)


if __name__ == '__main__':
    for f in (test_import_order, test_deltas_and_isolation, test_effective_constructors):
        f()
        print('[PASS] ' + f.__name__, flush=True)
