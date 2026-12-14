"""Train F1 100 Hz Stage 1 v2 base (clean Q3 X1 reward: lateral_swing_direction=0.0).

Supports two parallel training tracks sharing the exact same identified dynamics,
unclamped q_des, measured-pose ankle penalties, and shallower level-foot swing ref:
  1) Clean from-scratch track (default, for GM):
     6000 updates (4 x 1500) with pure-delay curriculum:
       s1 action [2, 4] ms   feedback [0, 3] ms
       s2 action [2, 7] ms   feedback [0, 5] ms
       s3 action [2, 10] ms  feedback [0, 8] ms
       s4 action [2, 12] ms  feedback [0, 10] ms
  2) Short warm-start track (--warm-start-r11, for slower local server):
     Loads verified r11 model_6000 Actor/Critic weights (rebuilds optimizers,
     restarts counter at 0) and trains 3000 updates by default (4 x 750; override
     via --segment-iterations, e.g. 500 for 2000 updates).

Pass --no-delay-curriculum to run directly at [2, 12] / [0, 10] ms.
Pass --resume-checkpoint PATH to resume an interrupted Stage 1 v2 run (model +
both optimizers restored, continuing from the exact segment covering saved iter).
Pass --smoke-iterations N --smoke-envs M for a short Isaac Gym verification run.
"""

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
import sys

TRAINING_ROOT = Path(__file__).resolve().parents[2]
PARENT_FILE = TRAINING_ROOT / 'configs' / 'warm_start_parent.json'
sys.path.insert(0, str(TRAINING_ROOT))
from humanoid.f1_contract import assert_training_admission
from humanoid.f1_stage1_v2_spec import (
    DELAY_SEGMENTS,
    PROFILE,
    RECIPE,
    SEGMENT_ITERATIONS,
    TASK,
    WARM_START_SEGMENT_ITERATIONS,
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_r11_parent(checkpoint, record):
    path = Path(checkpoint).expanduser().resolve(strict=True)
    digest = sha256(path)
    if digest != record['sha256']:
        raise ValueError('Parent checkpoint SHA differs from the registered r11 model')
    sidecar = Path(str(path) + '.f1.json')
    meta = json.loads(sidecar.read_text(encoding='utf-8'))
    if meta.get('checkpoint_sha256') != digest:
        raise ValueError('Parent sidecar checkpoint hash mismatch')
    for key, value in record['sidecar'].items():
        if meta.get(key) != value:
            raise ValueError('Parent sidecar mismatch: ' + key)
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
    print(f'[F1 stage1_v2] feedback buffer synced from current state, '
          f'max|lagged_dof_pos - dof_pos| = {gap:.3e}', flush=True)
    if gap > 1e-4:
        raise ValueError('Segment feedback buffer does not match the current joint state')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-delay-curriculum', action='store_true',
                        help='train directly at full [2,12]/[0,10] ms delay')
    parser.add_argument('--warm-start-r11', action='store_true',
                        help='warm-start Actor/Critic weights from registered r11 model_6000 (default 4x750=3000 updates)')
    parser.add_argument('--parent-checkpoint', default=str(TRAINING_ROOT / 'assets/warm_start/model_6000.pt'),
                        help='r11 parent checkpoint used with --warm-start-r11')
    parser.add_argument('--segment-iterations', type=int, default=0,
                        help='updates per delay segment (default 1500 from scratch, 750 with --warm-start-r11)')
    parser.add_argument('--resume-checkpoint', default=None,
                        help='resume an interrupted Stage 1 v2 run from own model_N.pt (+ .f1.json)')
    parser.add_argument('--smoke-iterations', type=int, default=0,
                        help='verification only: updates per segment instead of segment_iterations')
    parser.add_argument('--smoke-envs', type=int, default=0,
                        help='verification only: smaller num_envs override')
    options, native_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + native_args

    if options.warm_start_r11 and options.resume_checkpoint:
        raise ValueError('Use either --warm-start-r11 or --resume-checkpoint, not both')

    init_mode = 'warm_start_r11' if options.warm_start_r11 else 'from_scratch'
    segment_iterations = (
        options.segment_iterations
        if options.segment_iterations > 0
        else (WARM_START_SEGMENT_ITERATIONS if options.warm_start_r11 else SEGMENT_ITERATIONS)
    )
    total_iterations = segment_iterations * len(DELAY_SEGMENTS)

    physical = assert_training_admission()
    if physical.get('profile') != PROFILE:
        raise ValueError('Select the identified 100 Hz launch configuration')

    import isaacgym  # noqa: F401
    import torch
    from humanoid.envs.f1.f1_stage1_v2_100hz import POLICY_DT, register_stage1_v2_task
    from humanoid.f1_contract import verify_checkpoint
    from humanoid.utils import get_args

    args = get_args()
    train = physical['training']
    if args.task != TASK or args.resume or args.checkpoint_path:
        raise ValueError('Use --warm-start-r11 or --resume-checkpoint instead of native --resume/--checkpoint_path')
    for key in ('num_envs', 'seed'):
        override = getattr(args, key)
        if override is not None and override != train[key]:
            if not (options.smoke_envs and key == 'num_envs' and override == options.smoke_envs):
                raise ValueError(f'--{key} must match the identified profile ({train[key]})')
    if args.max_iterations is not None and args.max_iterations != total_iterations and not options.smoke_iterations:
        raise ValueError(f'--max_iterations must match Stage 1 v2 budget ({total_iterations})')

    delay_curriculum = not options.no_delay_curriculum
    registry = register_stage1_v2_task(
        physical,
        delay_curriculum=delay_curriculum,
        init_mode=init_mode,
        segment_iterations=segment_iterations,
    )
    env, cfg = registry.make_env(name=args.task, args=args)
    dr = cfg.domain_rand
    if (not isclose(env.dt, POLICY_DT, rel_tol=1e-7)
            or not (dr.add_lag and dr.add_dof_lag and dr.enable_delivery)
            or dr.delivery_tau_d != physical['delivery']['tau_s']
            or cfg.rewards.scales.lateral_swing_direction != 0.0
            or env.ankle_map is not None
            or env.ankle_margin_map is None):
        raise ValueError('Effective timing, rewards, actuator dynamics, or ankle margin map differ from Stage 1 v2 spec')

    runner, train_cfg, _ = registry.make_alg_runner(env=env, name=args.task, args=args)
    print(f'[F1 stage1_v2] policy_dt={env.dt:g} s, stride={cfg.env.observation_history_stride}, '
          f'rollout={runner.num_steps_per_env}, policy={train_cfg.runner.policy_class_name}', flush=True)
    print(f'[F1 stage1_v2] q_des_clamp=OFF, lateral_swing_direction={cfg.rewards.scales.lateral_swing_direction}, '
          f'vel_progress=(fwd={cfg.rewards.forward_progress_bonus_scale}, '
          f'lat={cfg.rewards.lateral_progress_bonus_scale}, '
          f'turn={cfg.rewards.forward_turn_progress_bonus_scale}), '
          f'lin_vel_x={cfg.commands.ranges.lin_vel_x} (sagittal_pin=OFF), '
          f'pitch_floor=({cfg.rewards.ankle_pitch_soft_lower_rad}, '
          f'scale={cfg.rewards.ankle_pitch_soft_lower_scale_rad}, '
          f'weight={cfg.rewards.scales.ankle_pitch_soft_lower}), '
          f'motor_margin=(thr={cfg.rewards.ankle_motor_margin_threshold_rad}, '
          f'scale={cfg.rewards.ankle_motor_margin_scale_rad}, '
          f'weight={cfg.rewards.scales.ankle_motor_margin})', flush=True)
    print(f'[F1 stage1_v2] swing_delta={cfg.rewards.final_swing_joint_delta_pos[:6]} '
          f'sha256={cfg.identification_sha256}', flush=True)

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
        print(f'[F1 stage1_v2] resumed iteration={start_iteration} budget={total_iterations} '
              f'segment_iterations={segment_iterations} sha256={resume_meta["checkpoint_sha256"]}', flush=True)
    elif options.warm_start_r11:
        record = json.loads(PARENT_FILE.read_text(encoding='utf-8'))
        parent_path, _ = verify_r11_parent(options.parent_checkpoint, record)
        saved = torch.load(str(parent_path), map_location='cpu')
        if saved.get('iter') != record['iteration']:
            raise ValueError('Parent tensor iteration differs from the registered r11 model')
        policy = runner.alg.actor_critic
        policy.load_state_dict(saved['model_state_dict'], strict=True)
        learning_rate = runner.alg.optimizer.param_groups[0]['lr']
        runner.alg.optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
        runner.alg.state_estimator_optimizer = torch.optim.Adam(
            policy.state_estimator.parameters(), lr=learning_rate)
        runner.current_learning_iteration = 0
        runner.it = 0
        runner.parent_checkpoint = {
            'path': str(parent_path),
            'sha256': record['sha256'],
            'task': record['task'],
            'iteration': record['iteration'],
        }
        start_iteration = 0
        print(f'[F1 stage1_v2] init=warm_start_r11 parent={record["source_task_id"]}@iter{record["iteration"]} '
              f'sha256={record["sha256"]} budget={total_iterations} segment_iterations={segment_iterations}',
              flush=True)
    else:
        start_iteration = 0
        print(f'[F1 stage1_v2] init=from_scratch budget={total_iterations} '
              f'segment_iterations={segment_iterations} delay_curriculum={delay_curriculum}', flush=True)

    if delay_curriculum:
        completed_segments, within = divmod(start_iteration, segment_iterations)
        if completed_segments >= len(DELAY_SEGMENTS):
            print(f'[F1 stage1_v2] iteration {start_iteration} already covers all segments', flush=True)
            return
        schedule = [
            (seg, segment_iterations - within if i == completed_segments else segment_iterations)
            for i, seg in enumerate(DELAY_SEGMENTS) if i >= completed_segments
        ]
        for segment, iterations in schedule:
            iterations = options.smoke_iterations or iterations
            set_delay_ranges(env, segment['action_ms'], segment['feedback_ms'])
            print(f'[F1 stage1_v2] {segment["name"]} action={segment["action_ms"]} ms '
                  f'feedback={segment["feedback_ms"]} ms iterations={iterations}', flush=True)
            runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=False)
    else:
        remaining = options.smoke_iterations or max(0, total_iterations - start_iteration)
        if remaining <= 0:
            print(f'[F1 stage1_v2] iteration {start_iteration} already meets budget {total_iterations}', flush=True)
            return
        print(f'[F1 stage1_v2] direct full delay action={dr.lag_timesteps_range} ms '
              f'feedback={dr.dof_lag_timesteps_range} ms iterations={remaining}', flush=True)
        runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)

    print('[F1 stage1_v2] done', flush=True)


if __name__ == '__main__':
    main()
