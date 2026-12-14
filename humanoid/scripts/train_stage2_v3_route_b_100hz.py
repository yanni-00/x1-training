"""Train F1 100 Hz Route B Stage 2 (stage2_v3) directly from Stage 1 v3 model_3000.pt (9000 cum).

Designed for automated chaining right after Route B Stage 1 (TASK_20261210_345) completes:
  * Loads Actor/Critic weights from Stage 1 v3 model_3000.pt (which already converged at
    r14/r18-validated [5,40]/[0,40] ms + 7 ms ankle delivery LPF), rebuilds both Adam
    optimizers, resets update counter to 0, and trains 2500 updates directly at full
    [5,40]/[0,40] ms delay + 7 ms ankle LPF (cumulative 9000 + 2500 = 11500 updates).
  * Applies Q3 Stage 2 low-lift narrowing ([0.02, 0.04] m, lin_vel_x=[0.1, 0.4],
    heading=False, yaw_hold=True + raw_yaw_cmd stand/mode gating, stand=[4, 5] s) while
    preserving F1 dual measured-pose ankle constraints, unclamped q_des, gentle lateral
    progress bonus (fwd=1.0, lat=0.6, turn=0.5), and lateral_swing_direction=0.0.
  * Writes to logs/f1_walk_stage2_v3_route_b_100hz/ with recipe='stage2_v3_100hz' so
    replay_stage2_q3.py --recipe stage2_v3 and tools/check_policy_jacobian_gate.py work
    directly without extra flags.

Usage (with .f1.json sidecar next to model_3000.pt):
  python humanoid/scripts/train_stage2_v3_route_b_100hz.py --task f1_walk_stage2 --headless

Usage (when GM model download only provides model_3000.pt without .f1.json):
  python humanoid/scripts/train_stage2_v3_route_b_100hz.py --task f1_walk_stage2 --headless \
    --parent-checkpoint assets/warm_start_stage2_v3_route_b/model_3000.pt \
    --parent-source-task TASK_20261210_345
"""

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
import sys

TRAINING_ROOT = Path(__file__).resolve().parents[2]
IDENT_FILE = TRAINING_ROOT / 'configs' / 'parameter_identification.json'
sys.path.insert(0, str(TRAINING_ROOT))

from humanoid.f1_contract import assert_training_admission
from humanoid.f1_stage2_v3_spec import (
    DELIVERY_TAU_S,
    FINAL_ACTION_DELAY_MS,
    FINAL_FEEDBACK_DELAY_MS,
    FORWARD_VX_RANGE,
    LATERAL_PROGRESS_BONUS_SCALE,
    PROFILE,
    RECIPE,
    ROUTE_B_ITERATIONS,
    ROUTE_B_PARENT_CUMULATIVE_ITERATIONS,
    ROUTE_B_PARENT_ITERATION,
    ROUTE_B_PARENT_RECIPE,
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


def verify_stage1_v3_parent(
    checkpoint,
    expected_sha256=None,
    parent_source_task=None,
    expected_iteration=ROUTE_B_PARENT_ITERATION,
):
    """Verify Route B Stage 1 v3 parent checkpoint (supports both sidecar and GM raw .pt)."""
    path = Path(checkpoint).expanduser().resolve(strict=True)
    digest = sha256(path)
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        raise ValueError(f'Parent checkpoint SHA mismatch: got {digest}, expected {expected_sha256}')

    sidecar = Path(str(path) + '.f1.json')
    ident_sha = sha256(IDENT_FILE)
    if sidecar.is_file():
        meta = json.loads(sidecar.read_text(encoding='utf-8'))
        if meta.get('checkpoint_sha256') != digest:
            raise ValueError('Parent sidecar checkpoint_sha256 mismatch')
        if meta.get('task') != 'f1_walk_stage1':
            raise ValueError(f'Expected stage1 parent task, got {meta.get("task")!r}')
        if meta.get('recipe') != ROUTE_B_PARENT_RECIPE:
            raise ValueError(
                f'Expected parent recipe {ROUTE_B_PARENT_RECIPE!r}, got {meta.get("recipe")!r}'
            )
        if int(meta.get('iteration', -1)) != int(expected_iteration):
            raise ValueError(
                f'Expected parent iteration {expected_iteration}, got {meta.get("iteration")!r}'
            )
        if meta.get('identification_sha256') != ident_sha:
            raise ValueError('Parent identification_sha256 differs from current parameter_identification.json')
        if not isclose(float(meta.get('delivery_tau_s_override', 0.0)), DELIVERY_TAU_S, rel_tol=1e-9):
            raise ValueError('Parent sidecar delivery_tau_s_override must be 0.007 s')
        if list(meta.get('final_delay_action_ms') or []) != list(FINAL_ACTION_DELAY_MS):
            raise ValueError('Parent sidecar final_delay_action_ms must be [5, 40]')
        if list(meta.get('final_delay_feedback_ms') or []) != list(FINAL_FEEDBACK_DELAY_MS):
            raise ValueError('Parent sidecar final_delay_feedback_ms must be [0, 40]')
        return path, digest, {
            'path': str(path),
            'sha256': digest,
            'task': meta['task'],
            'recipe': meta['recipe'],
            'iteration': int(expected_iteration),
            'cumulative_iterations': ROUTE_B_PARENT_CUMULATIVE_ITERATIONS,
            'source_task': parent_source_task or meta.get('source_task'),
            'sidecar_verified': True,
        }

    if not parent_source_task:
        raise ValueError(
            f'Missing sidecar {sidecar.name}; pass --parent-source-task <GM_TASK_ID> '
            f'(e.g. TASK_20261210_345) when chaining directly from a GM-downloaded model_3000.pt'
        )
    return path, digest, {
        'path': str(path),
        'sha256': digest,
        'task': 'f1_walk_stage1',
        'recipe': ROUTE_B_PARENT_RECIPE,
        'iteration': int(expected_iteration),
        'cumulative_iterations': ROUTE_B_PARENT_CUMULATIVE_ITERATIONS,
        'source_task': str(parent_source_task),
        'sidecar_verified': False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--parent-checkpoint',
        default=str(TRAINING_ROOT / 'assets/warm_start_stage2_v3_route_b/model_3000.pt'),
        help='Stage 1 v3 model_3000.pt (9000 cumulative updates)',
    )
    parser.add_argument(
        '--parent-source-task',
        default=None,
        help='GM task ID of Stage 1 v3 parent (e.g. TASK_20261210_345); required if .f1.json sidecar is absent',
    )
    parser.add_argument(
        '--parent-sha256',
        default=None,
        help='Optional expected SHA256 hex digest of parent model_3000.pt',
    )
    parser.add_argument(
        '--iterations',
        type=int,
        default=ROUTE_B_ITERATIONS,
        help=f'Total Route B Stage 2 updates (default {ROUTE_B_ITERATIONS})',
    )
    parser.add_argument(
        '--resume-checkpoint',
        default=None,
        help='Resume an interrupted Route B Stage 2 run from own model_N.pt (+ .f1.json)',
    )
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
    from humanoid.envs.f1.f1_stage2_v3_100hz import POLICY_DT, register_stage2_v3_route_b_task
    from humanoid.f1_contract import verify_checkpoint
    from humanoid.utils import get_args

    args = get_args()
    train = physical['training']
    if args.task != TASK:
        raise ValueError(f'Use --task {TASK} for Route B Stage 2 training')
    if train['task'] != 'f1_walk_stage1':
        raise ValueError('The identified profile must still describe the stage-one parent')
    if args.resume or args.checkpoint_path:
        raise ValueError('Use --parent-checkpoint or --resume-checkpoint instead of native --resume/--checkpoint_path')
    for key in ('num_envs', 'seed'):
        override = getattr(args, key)
        if override is not None and override != train[key]:
            if not (options.smoke_envs and key == 'num_envs' and override == options.smoke_envs):
                raise ValueError(f'--{key} must match the identified profile ({train[key]})')
    if args.max_iterations is not None and args.max_iterations != total_iterations and not options.smoke_iterations:
        raise ValueError(f'--max_iterations must match Route B Stage 2 budget ({total_iterations})')

    registry = register_stage2_v3_route_b_task(physical, iterations=total_iterations)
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
        raise ValueError('Effective Route B Stage 2 env config differs from registered spec')

    runner, train_cfg, _ = registry.make_alg_runner(env=env, name=args.task, args=args)
    print(f'[F1 stage2_v3_route_b] policy_dt={env.dt:g} s, stride={cfg.env.observation_history_stride}, '
          f'rollout={runner.num_steps_per_env}, policy={train_cfg.runner.policy_class_name}', flush=True)
    print(f'[F1 stage2_v3_route_b] direct full delay=({dr.lag_timesteps_range}/{dr.dof_lag_timesteps_range}) ms '
          f'delivery_tau={dr.delivery_tau_d} s stand={cfg.commands.gait_time_range["stand"]} s', flush=True)
    print(f'[F1 stage2_v3_route_b] heading={cfg.commands.heading_command} yaw_hold={cfg.commands.yaw_hold} '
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
        print(f'[F1 stage2_v3_route_b] resumed iteration={start_iteration} budget={total_iterations} '
              f'sha256={resume_meta["checkpoint_sha256"]}', flush=True)
    else:
        parent_path, digest, parent_info = verify_stage1_v3_parent(
            options.parent_checkpoint,
            expected_sha256=options.parent_sha256,
            parent_source_task=options.parent_source_task,
        )
        saved = torch.load(str(parent_path), map_location='cpu')
        if saved.get('iter') != ROUTE_B_PARENT_ITERATION:
            raise ValueError(
                f'Parent tensor iter mismatch: got {saved.get("iter")}, expected {ROUTE_B_PARENT_ITERATION}'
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
        runner.parent_checkpoint = parent_info
        start_iteration = 0
        print(f'[F1 stage2_v3_route_b] init=warm_start_stage1_v3_9000 parent={parent_path.name}@iter{ROUTE_B_PARENT_ITERATION} '
              f'source_task={parent_info["source_task"]} sidecar={parent_info["sidecar_verified"]} '
              f'sha256={digest} budget={total_iterations}', flush=True)

    remaining = options.smoke_iterations or max(0, total_iterations - start_iteration)
    if remaining <= 0:
        print(f'[F1 stage2_v3_route_b] iteration {start_iteration} already meets budget {total_iterations}', flush=True)
        return
    runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)
    print('[F1 stage2_v3_route_b] done', flush=True)


if __name__ == '__main__':
    main()
