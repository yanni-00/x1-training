"""r30 (Plan A v1): branch the original r21 lateral-swing recipe (w60) off r20 model_4000
(TASK_20261123_017) and FRONT-LOAD the r27 continuous forward-pitch decay bonus from the very
first update, so straight-walk posture is constrained in the same round that lateral w60 is
introduced. 1000 updates -> 5000; emit 4400/4500/4700/5000 to watch whether straight pitch holds
pitch>=-9 and vx>=0.22 while lateral is learning."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from humanoid.f1_contract import assert_training_admission, verify_checkpoint, write_checkpoint_metadata


PARENT_TASK = 'TASK_20261123_017'
PARENT_ITERATION = 4000
PARENT_SHA256 = '563cda98ea48fae2ec35d5fd039ddd2da1e650144e0868d3d9350a6fe0527d22'
PARENT_SIZE = 10_324_999
SAVE_INTERVAL = 100


def download_parent(url, path, physical):
    target = urlsplit(url)
    if target.scheme != 'https' or not target.hostname or target.username or target.password:
        raise ValueError('GM parent source requires an HTTPS checkpoint delivery URL')
    try:
        subprocess.run(
            ['curl', '--silent', '--fail', '--location', '--proto', '=https',
             '--proto-redir', '=https', '--max-time', '60', '--max-filesize',
             str(PARENT_SIZE), '--output', str(path), '--config', '-'],
            input=f'url = {json.dumps(url)}\n', text=True, check=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        raise RuntimeError('Could not download the GM parent checkpoint') from None
    if path.stat().st_size != PARENT_SIZE or hashlib.sha256(path.read_bytes()).hexdigest() != PARENT_SHA256:
        raise ValueError('GM parent download does not match the registered checkpoint')
    write_checkpoint_metadata(path, 'f1_walk_stage1', PARENT_ITERATION,
                              physical_model=physical, goal_revision='F1-WALK-v3')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parent_source = parser.add_mutually_exclusive_group(required=True)
    parent_source.add_argument('--parent-checkpoint', type=Path)
    parent_source.add_argument('--parent-download-url')
    parser.add_argument('--parent-iteration', required=True, type=int)
    parser.add_argument('--log-root', default='default')
    resume, native_args = parser.parse_known_args()
    sys.argv = [sys.argv[0], *native_args]

    physical = assert_training_admission()
    if physical.get('kind') != 'owner_baseline' or physical['delivery']['enabled']:
        raise ValueError('Requires the owner no-filter simulation baseline')
    if resume.parent_iteration != PARENT_ITERATION:
        raise ValueError('This continuation requires the registered r20 model_4000 checkpoint')
    with ExitStack() as resources:
        parent_path = resume.parent_checkpoint
        if resume.parent_download_url:
            download_dir = Path(resources.enter_context(TemporaryDirectory(prefix='f1-parent-')))
            parent_path = download_parent(resume.parent_download_url, download_dir / 'model_4000.pt',
                                          physical)
        parent, metadata = verify_checkpoint(parent_path, required_task='f1_walk_stage1',
                                             required_iteration=PARENT_ITERATION)
        if metadata['checkpoint_sha256'] != PARENT_SHA256:
            raise ValueError('Local checkpoint differs from the registered r20 parent')
        train(resume.log_root, parent, metadata)


def train(log_root, parent, metadata):
    import isaacgym  # noqa: F401
    from humanoid.algo.ppo.actor_critic_f1_equivariant import register_policy_class
    from humanoid.envs import task_registry
    from humanoid.envs.f1.f1_equivariant_config import F1EquivariantCfgPPO
    from humanoid.envs.f1.f1_forward_pitch_decay_50hz import (
        F1ForwardPitchDecay50HzCfg, F1ForwardPitchDecay50HzEnv)
    from humanoid.utils import get_args

    args = get_args()
    if args.task != 'f1_walk_stage1' or args.resume or args.checkpoint_path:
        raise ValueError('Use the explicit parent arguments for F1 stage-one warm start')
    if args.max_iterations is None or args.max_iterations <= 0:
        raise ValueError('Specify a positive number of additional updates')
    register_policy_class()

    class _R30CfgPPO(F1EquivariantCfgPPO):
        class runner(F1EquivariantCfgPPO.runner):
            save_interval = SAVE_INTERVAL

    ppo_cfg = _R30CfgPPO()
    if ppo_cfg.runner.save_interval != SAVE_INTERVAL:
        raise ValueError('save_interval must be %d to emit 4400/4500/4700/5000' % SAVE_INTERVAL)
    task_registry.register(args.task, F1ForwardPitchDecay50HzEnv,
                           F1ForwardPitchDecay50HzCfg(), ppo_cfg)
    env, cfg = task_registry.make_env(name=args.task, args=args)
    if cfg.domain_rand.enable_delivery or cfg.sim.dt * cfg.control.decimation != 1 / 50:
        raise ValueError('Effective controls differ from the 50 Hz no-filter baseline')
    effective = float(cfg.rewards.scales.lateral_swing_direction) * cfg.sim.dt * cfg.control.decimation
    if abs(effective - 60.0 * 0.02) > 1e-9:
        raise ValueError('Effective lateral_swing_direction coefficient differs from 60*dt')
    if abs(float(cfg.rewards.scales.forward_pitch_bonus) - 1.0) > 1e-9:
        raise ValueError('forward_pitch_bonus scale differs from the registered 1.0')
    if float(cfg.rewards.forward_pitch_span_deg) <= 0:
        raise ValueError('forward_pitch_span_deg must be positive')

    runner, train_cfg, _ = task_registry.make_alg_runner(
        env=env, name=args.task, args=args, log_root=log_root)
    runner.load(str(parent), load_optimizer=False)
    if runner.current_learning_iteration != PARENT_ITERATION:
        raise ValueError('Parent update counter differs from the requested checkpoint')

    print('[F1 command] ' + cfg.env.command_semantics, flush=True)
    print('[F1 reward] ' + cfg.env.reward_semantics, flush=True)
    print('[F1 policy] ' + train_cfg.runner.policy_class_name, flush=True)
    print('[F1 forward_pitch_decay] ref_lean_deg=' + str(cfg.rewards.forward_pitch_ref_lean_deg) +
          ' span_deg=' + str(cfg.rewards.forward_pitch_span_deg) +
          ' forward_pitch_bonus=' + str(cfg.rewards.scales.forward_pitch_bonus), flush=True)
    print('[F1 lateral_swing_direction] scale=' + str(cfg.rewards.scales.lateral_swing_direction) +
          ' (effective=' + str(effective) + ')', flush=True)
    print('[F1 save_interval] ' + str(train_cfg.runner.save_interval), flush=True)
    print(f'[F1 parent] {PARENT_TASK} {metadata["checkpoint_sha256"]} at {PARENT_ITERATION}, fresh optimizer',
          flush=True)
    runner.learn(num_learning_iterations=train_cfg.runner.max_iterations, init_at_random_ep_len=False)


if __name__ == '__main__':
    main()