"""Track 2 (Minimal-delta fallback): Train F1 100 Hz ankle-safe continuation from r18_7500 (+2000 updates).

Warm-starts weights-only from real-robot-validated r18_7500 (assets/warm_start_r18/model_1500.pt),
keeping r18's exact [5,40]/[0,40] ms + 7 ms ankle delivery LPF, nominal physics center
(nominal_identification=True, no heavy knee-viscous DR jump), heading=False, yaw_hold=False,
low-lift [0.02,0.04], lin_vel_x [0.1,0.4], and short stand [2,3] s while adding ONLY the
proven F1 ankle safety package:
  * All-mode dual measured-pose ankle penalties (pitch >= -0.38/-1.0 & motor_margin >= 0.35/-1.0)
  * Shallower level-foot SWING_JOINT_DELTA (-0.20 / +0.28 / -0.08 rad)
  * Unclamped q_des, lateral_swing_direction=0.0, symmetric velocity progress (1.0/0.6/0.5).

Usage (GM):
  python humanoid/scripts/train_r18_ankle_safe_100hz.py --task f1_walk_stage2 --headless
"""

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
import sys

TRAINING_ROOT = Path(__file__).resolve().parents[2]
PARENT_FILE = TRAINING_ROOT / 'configs' / 'warm_start_r18_parent.json'
sys.path.insert(0, str(TRAINING_ROOT))

from humanoid.f1_contract import assert_training_admission
from humanoid.f1_stage2_r14_spec import (
    ACTION_DELAY_MS,
    DELIVERY_TAU_S,
    FEEDBACK_DELAY_MS,
    FORWARD_VX_RANGE,
    LATERAL_PROGRESS_BONUS_SCALE,
    PROFILE,
    R18_SAFE_ITERATIONS,
    R18_SAFE_RECIPE,
    TARGET_FEET_HEIGHT,
    TARGET_FEET_HEIGHT_MAX,
    TASK,
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_r18_parent(checkpoint, record):
    path = Path(checkpoint).expanduser().resolve(strict=True)
    digest = sha256(path)
    if digest != record['sha256']:
        raise ValueError(f'Parent checkpoint SHA mismatch: got {digest}, expected {record["sha256"]}')
    sidecar = Path(str(path) + '.f1.json')
    meta = json.loads(sidecar.read_text(encoding='utf-8'))
    if meta.get('checkpoint_sha256') != digest:
        raise ValueError('Parent sidecar checkpoint_sha256 mismatch')
    for key, value in record['sidecar'].items():
        if meta.get(key) != value:
            raise ValueError(f'Parent sidecar mismatch for {key}: got {meta.get(key)!r}, expected {value!r}')
    return path, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--parent-checkpoint',
        default=str(TRAINING_ROOT / 'assets/warm_start_r18/model_1500.pt'),
        help='r18_7500 model_1500.pt with its .f1.json sidecar',
    )
    parser.add_argument('--iterations', type=int, default=R18_SAFE_ITERATIONS)
    parser.add_argument('--resume-checkpoint', default=None)
    parser.add_argument('--smoke-iterations', type=int, default=0)
    parser.add_argument('--smoke-envs', type=int, default=0)
    options, native_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + native_args

    total_iterations = int(options.iterations)
    if total_iterations <= 0:
        raise ValueError('--iterations must be positive')

    physical = assert_training_admission()
    if physical.get('profile') != PROFILE:
        raise ValueError('Select the identified 100 Hz launch configuration')

    import isaacgym  # noqa: F401
    import torch
    from humanoid.envs.f1.f1_stage2_r14_100hz import POLICY_DT, register_r18_ankle_safe_task
    from humanoid.f1_contract import verify_checkpoint
    from humanoid.utils import get_args

    args = get_args()
    train = physical['training']
    if args.task != TASK:
        raise ValueError(f'Use --task {TASK} for r18_ankle_safe training')
    if args.resume or args.checkpoint_path:
        raise ValueError('Use --parent-checkpoint or --resume-checkpoint instead of native --resume/--checkpoint_path')
    for key in ('num_envs', 'seed'):
        override = getattr(args, key)
        if override is not None and override != train[key]:
            if not (options.smoke_envs and key == 'num_envs' and override == options.smoke_envs):
                raise ValueError(f'--{key} must match the identified profile ({train[key]})')
    if args.max_iterations is not None and args.max_iterations != total_iterations and not options.smoke_iterations:
        raise ValueError(f'--max_iterations must match budget ({total_iterations})')

    registry = register_r18_ankle_safe_task(physical, iterations=total_iterations)
    env, cfg = registry.make_env(name=args.task, args=args)
    dr = cfg.domain_rand
    if (not isclose(env.dt, POLICY_DT, rel_tol=1e-7)
            or not (dr.add_lag and dr.add_dof_lag and dr.enable_delivery)
            or not isclose(dr.delivery_tau_d, DELIVERY_TAU_S, rel_tol=1e-9)
            or list(dr.lag_timesteps_range) != list(ACTION_DELAY_MS)
            or list(dr.dof_lag_timesteps_range) != list(FEEDBACK_DELAY_MS)
            or not cfg.env.nominal_identification
            or cfg.commands.heading_command
            or cfg.commands.yaw_hold
            or cfg.commands.gait_time_range['stand'] != [2, 3]
            or list(cfg.commands.ranges.lin_vel_x) != list(FORWARD_VX_RANGE)
            or (cfg.rewards.target_feet_height, cfg.rewards.target_feet_height_max) != (
                TARGET_FEET_HEIGHT, TARGET_FEET_HEIGHT_MAX)
            or cfg.rewards.scales.lateral_swing_direction != 0.0
            or cfg.rewards.lateral_progress_bonus_scale != LATERAL_PROGRESS_BONUS_SCALE
            or env.ankle_map is not None
            or env.ankle_margin_map is None):
        raise ValueError('Effective r18_ankle_safe env config differs from registered spec')

    runner, train_cfg, _ = registry.make_alg_runner(env=env, name=args.task, args=args)
    print(f'[F1 r18_ankle_safe] policy_dt={env.dt:g} s, stride={cfg.env.observation_history_stride}, '
          f'rollout={runner.num_steps_per_env}, policy={train_cfg.runner.policy_class_name}', flush=True)
    print(f'[F1 r18_ankle_safe] delay=({dr.lag_timesteps_range}/{dr.dof_lag_timesteps_range}) ms '
          f'delivery_tau={dr.delivery_tau_d} s nominal_only={cfg.env.nominal_identification} '
          f'stand={cfg.commands.gait_time_range["stand"]} s heading={cfg.commands.heading_command} '
          f'yaw_hold={cfg.commands.yaw_hold}', flush=True)
    print(f'[F1 r18_ankle_safe] lin_vel_x={list(cfg.commands.ranges.lin_vel_x)} '
          f'feet_window=({cfg.rewards.target_feet_height},{cfg.rewards.target_feet_height_max}) '
          f'vel_progress=(fwd={cfg.rewards.forward_progress_bonus_scale}, '
          f'lat={cfg.rewards.lateral_progress_bonus_scale}, '
          f'turn={cfg.rewards.forward_turn_progress_bonus_scale}) '
          f'q_des_clamp=OFF lateral_swing_direction={cfg.rewards.scales.lateral_swing_direction}', flush=True)

    if options.resume_checkpoint:
        resume_path = Path(options.resume_checkpoint).expanduser().resolve(strict=True)
        resume_path, resume_meta = verify_checkpoint(resume_path, required_task=TASK)
        if resume_meta.get('recipe') != R18_SAFE_RECIPE:
            raise ValueError(f'Resume recipe mismatch: expected {R18_SAFE_RECIPE}, got {resume_meta.get("recipe")}')
        runner.load(str(resume_path), load_optimizer=True)
        start_iteration = runner.current_learning_iteration
        runner.parent_checkpoint = {
            'path': str(resume_path),
            'sha256': resume_meta['checkpoint_sha256'],
            'task': resume_meta['task'],
            'iteration': resume_meta['iteration'],
        }
    else:
        record = json.loads(PARENT_FILE.read_text(encoding='utf-8'))
        parent_path, _ = verify_r18_parent(options.parent_checkpoint, record)
        saved = torch.load(str(parent_path), map_location='cpu')
        if saved.get('iter') != record['iteration']:
            raise ValueError(f'Parent tensor iter mismatch: got {saved.get("iter")}, expected {record["iteration"]}')
        policy = runner.alg.actor_critic
        policy.load_state_dict(saved['model_state_dict'], strict=True)
        learning_rate = runner.alg.optimizer.param_groups[0]['lr']
        runner.alg.optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
        runner.alg.state_estimator_optimizer = torch.optim.Adam(
            policy.state_estimator.parameters(), lr=learning_rate
        )
        runner.current_learning_iteration = 0
        runner.it = 0
        runner.parent_checkpoint = {
            'path': str(parent_path),
            'sha256': record['sha256'],
            'task': record['task'],
            'iteration': record['iteration'],
            'cumulative_iterations': 7500,
        }
        start_iteration = 0
        print(f'[F1 r18_ankle_safe] init=warm_start_r18_7500 parent={record["source_experiment"]}@iter{record["iteration"]} '
              f'sha256={record["sha256"]} budget={total_iterations}', flush=True)

    remaining = options.smoke_iterations or max(0, total_iterations - start_iteration)
    if remaining <= 0:
        print(f'[F1 r18_ankle_safe] iteration {start_iteration} already meets budget {total_iterations}', flush=True)
        return
    runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)
    print('[F1 r18_ankle_safe] done', flush=True)


if __name__ == '__main__':
    main()
