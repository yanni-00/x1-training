"""Train F1 100 Hz Stage 2 v3 robust-delay continuation from Stage 2 v2 model_2500.pt (11500 cum).

Loads Actor/Critic weights from registered Stage 2 v2 model_2500.pt, rebuilds both Adam
optimizers, resets counter to 0, and trains 2000 updates through a 3-segment smooth delay
ramp to restore r18 real-robot phase margin while preserving F1 dual ankle constraints,
low-lift [0.02, 0.04] m, and yaw_hold:
  d1: action [5, 20] ms, feedback [0, 15] ms   (500 updates)
  d2: action [5, 30] ms, feedback [0, 25] ms   (500 updates)
  d3: action [5, 40] ms, feedback [0, 40] ms   (1000 updates)
Ankle torque delivery_tau_d = 7 ms throughout; stand duration = [4, 5] s.

Usage (GM / local server):
  python humanoid/scripts/train_stage2_v3_100hz.py --task f1_walk_stage2 --headless

Optional flags:
  --parent-checkpoint PATH  override warm-start checkpoint (default: assets/warm_start_stage2_v3/model_2500.pt)
  --no-delay-curriculum     skip d1/d2 ramp and train 2000 updates directly at [5,40]/[0,40] ms
  --resume-checkpoint PATH  resume an interrupted Stage 2 v3 run (model + optimizers)
  --smoke-iterations N --smoke-envs M  short Isaac Gym verification run
"""

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
import sys

TRAINING_ROOT = Path(__file__).resolve().parents[2]
PARENT_FILE = TRAINING_ROOT / 'configs' / 'warm_start_stage2_v3_parent.json'
sys.path.insert(0, str(TRAINING_ROOT))

from humanoid.f1_contract import assert_training_admission
from humanoid.f1_stage2_v3_spec import (
    DELAY_SEGMENTS,
    DELIVERY_TAU_S,
    FINAL_ACTION_DELAY_MS,
    FINAL_FEEDBACK_DELAY_MS,
    FORWARD_VX_RANGE,
    ITERATIONS,
    LATERAL_PROGRESS_BONUS_SCALE,
    PROFILE,
    RECIPE,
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


def verify_stage2_v2_parent(checkpoint, record):
    path = Path(checkpoint).expanduser().resolve(strict=True)
    digest = sha256(path)
    if digest != record['sha256']:
        raise ValueError(
            f'Parent checkpoint SHA mismatch: got {digest}, expected {record["sha256"]}'
        )
    sidecar = Path(str(path) + '.f1.json')
    meta = json.loads(sidecar.read_text(encoding='utf-8'))
    if meta.get('checkpoint_sha256') != digest:
        raise ValueError('Parent sidecar checkpoint_sha256 mismatch')
    for key, value in record['sidecar'].items():
        if meta.get(key) != value:
            raise ValueError(
                f'Parent sidecar mismatch for {key}: got {meta.get(key)!r}, expected {value!r}'
            )
    return path, meta


def set_delay_ranges(env, action_ms, feedback_ms):
    dr = env.cfg.domain_rand
    dr.add_lag = True
    dr.add_dof_lag = True
    dr.randomize_lag_timesteps = True
    dr.randomize_dof_lag_timesteps = True
    dr.randomize_lag_timesteps_perstep = False
    dr.randomize_dof_lag_timesteps_perstep = False
    dr.lag_timesteps_range = [int(action_ms[0]), int(action_ms[1])]
    dr.dof_lag_timesteps_range = [int(feedback_ms[0]), int(feedback_ms[1])]
    import torch
    n = env.num_envs
    env.lag_buffer = torch.zeros(n, env.num_actions, int(action_ms[1]) + 1, device=env.device)
    env.lag_timestep = torch.randint(int(action_ms[0]), int(action_ms[1]) + 1, (n,), device=env.device)
    env.dof_lag_buffer = torch.zeros(n, env.num_actions * 2, int(feedback_ms[1]) + 1, device=env.device)
    env.dof_lag_timestep = torch.randint(int(feedback_ms[0]), int(feedback_ms[1]) + 1, (n,), device=env.device)
    with torch.no_grad():
        current = torch.cat((env.dof_pos, env.dof_vel), dim=1).unsqueeze(-1)
        env.dof_lag_buffer[:] = current.repeat(1, 1, env.dof_lag_buffer.shape[-1])
        env.compute_observations()
        gap = (env.lagged_dof_pos - env.dof_pos).abs().max().item()
    print(f'[F1 stage2_v3] feedback buffer synced from current state, '
          f'max|lagged_dof_pos - dof_pos| = {gap:.3e}', flush=True)
    if gap > 1e-4:
        raise ValueError('Segment feedback buffer does not match the current joint state')


def remaining_delay_schedule(start_iteration, segments=DELAY_SEGMENTS):
    """Compute remaining (segment, iterations) pairs when resuming mid-ramp."""
    offset = 0
    schedule = []
    for seg in segments:
        seg_len = int(seg['iterations'])
        seg_end = offset + seg_len
        if start_iteration < seg_end:
            rem = seg_end - max(start_iteration, offset)
            schedule.append((seg, rem))
        offset = seg_end
    return schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--parent-checkpoint',
        default=str(TRAINING_ROOT / 'assets/warm_start_stage2_v3/model_2500.pt'),
        help='Stage 2 v2 model_2500.pt (11500 cumulative) with its .f1.json sidecar',
    )
    parser.add_argument(
        '--no-delay-curriculum',
        action='store_true',
        help='Skip d1/d2 ramp and train directly at full [5,40]/[0,40] ms delay',
    )
    parser.add_argument(
        '--resume-checkpoint',
        default=None,
        help='Resume an interrupted Stage 2 v3 run from own model_N.pt (+ .f1.json)',
    )
    parser.add_argument('--smoke-iterations', type=int, default=0)
    parser.add_argument('--smoke-envs', type=int, default=0)
    options, native_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + native_args

    physical = assert_training_admission()
    if physical.get('profile') != PROFILE:
        raise ValueError('Select the identified 100 Hz launch configuration')

    import isaacgym  # noqa: F401
    import torch
    from humanoid.envs.f1.f1_stage2_v3_100hz import POLICY_DT, register_stage2_v3_task
    from humanoid.f1_contract import verify_checkpoint
    from humanoid.utils import get_args

    args = get_args()
    train = physical['training']
    if args.task != TASK:
        raise ValueError(f'Use --task {TASK} for Stage 2 v3 training')
    if train['task'] != 'f1_walk_stage1':
        raise ValueError('The identified profile must still describe the stage-one parent')
    if args.resume or args.checkpoint_path:
        raise ValueError('Use --parent-checkpoint or --resume-checkpoint instead of native --resume/--checkpoint_path')
    for key in ('num_envs', 'seed'):
        override = getattr(args, key)
        if override is not None and override != train[key]:
            if not (options.smoke_envs and key == 'num_envs' and override == options.smoke_envs):
                raise ValueError(f'--{key} must match the identified profile ({train[key]})')
    if args.max_iterations is not None and args.max_iterations != ITERATIONS and not options.smoke_iterations:
        raise ValueError(f'--max_iterations must match Stage 2 v3 budget ({ITERATIONS})')

    delay_curriculum = not options.no_delay_curriculum
    registry = register_stage2_v3_task(physical, delay_curriculum=delay_curriculum, iterations=ITERATIONS)
    env, cfg = registry.make_env(name=args.task, args=args)
    dr = cfg.domain_rand
    if (not isclose(env.dt, POLICY_DT, rel_tol=1e-7)
            or not (dr.add_lag and dr.add_dof_lag and dr.enable_delivery)
            or not isclose(dr.delivery_tau_d, DELIVERY_TAU_S, rel_tol=1e-9)
            or list(dr.lag_timesteps_range) != list(FINAL_ACTION_DELAY_MS)
            or list(dr.dof_lag_timesteps_range) != list(FINAL_FEEDBACK_DELAY_MS)
            or cfg.commands.heading_command
            or not cfg.commands.yaw_hold
            or cfg.commands.gait_time_range['stand'] != [4, 5]
            or list(cfg.commands.ranges.lin_vel_x) != list(FORWARD_VX_RANGE)
            or (cfg.rewards.target_feet_height, cfg.rewards.target_feet_height_max) != (
                TARGET_FEET_HEIGHT, TARGET_FEET_HEIGHT_MAX)
            or cfg.rewards.scales.lateral_swing_direction != 0.0
            or cfg.rewards.lateral_progress_bonus_scale != LATERAL_PROGRESS_BONUS_SCALE
            or env.ankle_map is not None
            or env.ankle_margin_map is None):
        raise ValueError('Effective Stage 2 v3 env config differs from registered spec')

    runner, train_cfg, _ = registry.make_alg_runner(env=env, name=args.task, args=args)
    print(f'[F1 stage2_v3] policy_dt={env.dt:g} s, stride={cfg.env.observation_history_stride}, '
          f'rollout={runner.num_steps_per_env}, policy={train_cfg.runner.policy_class_name}', flush=True)
    print(f'[F1 stage2_v3] delivery_tau={dr.delivery_tau_d} s (r18=0.007), '
          f'delay_curriculum={delay_curriculum}, final_delay=({dr.lag_timesteps_range}/{dr.dof_lag_timesteps_range}) ms, '
          f'stand={cfg.commands.gait_time_range["stand"]} s', flush=True)
    print(f'[F1 stage2_v3] heading={cfg.commands.heading_command} yaw_hold={cfg.commands.yaw_hold} '
          f'lin_vel_x={list(cfg.commands.ranges.lin_vel_x)} '
          f'feet_window=({cfg.rewards.target_feet_height},{cfg.rewards.target_feet_height_max}) '
          f'vel_progress=(fwd={cfg.rewards.forward_progress_bonus_scale}, '
          f'lat={cfg.rewards.lateral_progress_bonus_scale}, '
          f'turn={cfg.rewards.forward_turn_progress_bonus_scale}) '
          f'q_des_clamp=OFF lateral_swing_direction={cfg.rewards.scales.lateral_swing_direction}', flush=True)

    if options.resume_checkpoint:
        resume_path = Path(options.resume_checkpoint).expanduser().resolve(strict=True)
        resume_path, resume_meta = verify_checkpoint(resume_path, required_task=TASK)
        if resume_meta.get('recipe') != RECIPE:
            raise ValueError(f'Resume checkpoint recipe mismatch: expected {RECIPE}, got {resume_meta.get("recipe")}')
        runner.load(str(resume_path), load_optimizer=True)
        start_iteration = runner.current_learning_iteration
        runner.parent_checkpoint = {
            'path': str(resume_path),
            'sha256': resume_meta['checkpoint_sha256'],
            'task': resume_meta['task'],
            'iteration': resume_meta['iteration'],
        }
        print(f'[F1 stage2_v3] resumed iteration={start_iteration} budget={ITERATIONS} '
              f'sha256={resume_meta["checkpoint_sha256"]}', flush=True)
    else:
        record = json.loads(PARENT_FILE.read_text(encoding='utf-8'))
        parent_path, _ = verify_stage2_v2_parent(options.parent_checkpoint, record)
        saved = torch.load(str(parent_path), map_location='cpu')
        if saved.get('iter') != record['iteration']:
            raise ValueError(
                f'Parent tensor iter mismatch: got {saved.get("iter")}, expected {record["iteration"]}'
            )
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
            'cumulative_iterations': record['cumulative_iterations'],
        }
        start_iteration = 0
        print(f'[F1 stage2_v3] init=warm_start_stage2_v2_11500 parent={record["source_run"]}@iter{record["iteration"]} '
              f'(cum={record["cumulative_iterations"]}) sha256={record["sha256"]} budget={ITERATIONS}',
              flush=True)

    if delay_curriculum:
        schedule = remaining_delay_schedule(start_iteration)
        if not schedule:
            print(f'[F1 stage2_v3] iteration {start_iteration} already covers all delay segments', flush=True)
            return
        for segment, seg_iters in schedule:
            run_iters = options.smoke_iterations or seg_iters
            set_delay_ranges(env, segment['action_ms'], segment['feedback_ms'])
            print(f'[F1 stage2_v3] {segment["name"]} action={segment["action_ms"]} ms '
                  f'feedback={segment["feedback_ms"]} ms delivery_tau={dr.delivery_tau_d} s '
                  f'iterations={run_iters}', flush=True)
            runner.learn(num_learning_iterations=run_iters, init_at_random_ep_len=False)
    else:
        remaining = options.smoke_iterations or max(0, ITERATIONS - start_iteration)
        if remaining <= 0:
            print(f'[F1 stage2_v3] iteration {start_iteration} already meets budget {ITERATIONS}', flush=True)
            return
        print(f'[F1 stage2_v3] direct full delay action={dr.lag_timesteps_range} ms '
              f'feedback={dr.dof_lag_timesteps_range} ms delivery_tau={dr.delivery_tau_d} s '
              f'iterations={remaining}', flush=True)
        runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)

    print('[F1 stage2_v3] done', flush=True)


if __name__ == '__main__':
    main()
