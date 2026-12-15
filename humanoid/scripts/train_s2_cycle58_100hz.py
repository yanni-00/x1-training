"""T218 model_1500 -> fresh Stage 2, 2000 updates, fixed [5,30]/[0,30] ms + 7 ms.

Relative checkpoint paths are resolved against TRAINING_ROOT, including under gm-run.
"""

import argparse
import json
from pathlib import Path
import sys

TRAINING_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TRAINING_ROOT))
from humanoid.f1_contract import assert_training_admission, sha256
from humanoid.f1_s2_cycle58_spec import (
    ITERATIONS, PARENT_ITERATION, PARENT_SHA256, RECIPE, TASK,
)

PARENT_FILE = TRAINING_ROOT / 'configs/warm_start_t218_parent.json'


def resolve_checkpoint_path(path):
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = TRAINING_ROOT / path
    return path.resolve(strict=True)


def verify_t218_parent(checkpoint, record):
    from humanoid.f1_contract import verify_checkpoint
    if record.get('sha256') != PARENT_SHA256 or record.get('iteration') != PARENT_ITERATION:
        raise ValueError('Manifest must bind the exact T218 model_1500.pt')
    path = resolve_checkpoint_path(checkpoint)
    if sha256(path) != PARENT_SHA256:
        raise ValueError('T218 parent checkpoint SHA256 mismatch')
    path, meta = verify_checkpoint(path, required_task='f1_walk_stage1', required_iteration=PARENT_ITERATION)
    for key, value in record['sidecar'].items():
        if meta.get(key) != value:
            raise ValueError('T218 parent sidecar mismatch: ' + key)
    return path, meta


def main(variant='lag30'):
    if variant not in ('lag30', 'lag25'):
        raise ValueError('Unknown T218 Stage 2 variant')
    recipe = RECIPE
    log_tag = 'stage2_from_t218'
    if variant == 'lag25':
        from humanoid.f1_stage2_from_t218_lag25_spec import RECIPE as recipe
        log_tag = 'stage2_from_t218_lag25'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-checkpoint', default='assets/warm_start_t218/model_1500.pt')
    parser.add_argument('--resume-checkpoint', default=None)
    parser.add_argument('--segment-updates', type=int, default=1000)
    parser.add_argument('--smoke-iterations', type=int, default=0)
    parser.add_argument('--smoke-envs', type=int, default=0)
    opts, native = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + native
    if opts.smoke_iterations < 0 or opts.smoke_envs < 0:
        raise ValueError('Smoke arguments must be nonnegative')
    physical = assert_training_admission()
    record = json.loads(PARENT_FILE.read_text(encoding='utf-8'))
    parent, _ = verify_t218_parent(opts.parent_checkpoint, record)

    import isaacgym  # noqa: F401 -- before torch and all environment imports
    import torch
    if variant == 'lag25':
        from humanoid.envs.f1.f1_stage2_from_t218_lag25_100hz import (
            assert_lag25_values as assert_values, register_stage2_from_t218_lag25_task as register_task,
        )
    else:
        from humanoid.envs.f1.f1_s2_cycle58_100hz import (
            assert_stage2_from_t218_values as assert_values, register_stage2_from_t218_task as register_task,
        )
    from humanoid.envs.f1.f1_stage1_r14_safe_100hz import assert_nominal_identification
    from humanoid.f1_contract import verify_checkpoint
    from humanoid.utils import get_args

    args = get_args()
    if args.task != TASK or args.resume or args.checkpoint_path:
        raise ValueError('Use --task f1_walk_stage2 and the dedicated parent/resume flags')
    for key in ('num_envs', 'seed'):
        value = getattr(args, key)
        smoke = key == 'num_envs' and opts.smoke_iterations and value == opts.smoke_envs
        if value is not None and value != physical['training'][key] and not smoke:
            raise ValueError('Training contract override rejected: ' + key)
    if args.max_iterations is not None and args.max_iterations != ITERATIONS:
        raise ValueError('Owner-specified Stage 2 budget is 2000 updates')
    registry = register_task(physical)
    env, cfg = registry.make_env(name=TASK, args=args)
    assert_nominal_identification(cfg, physical, delivery_tau_s=0.007)
    runner, ppo, _ = registry.make_alg_runner(env=env, name=TASK, args=args)
    assert_values(cfg, ppo)
    if env.ankle_map is not None or env.ankle_margin_map is None:
        raise ValueError('Require measured ankle rewards without q_des limiting')

    if opts.resume_checkpoint:
        path, meta = verify_checkpoint(resolve_checkpoint_path(opts.resume_checkpoint), required_task=TASK)
        if meta.get('recipe') != recipe or meta.get('parent_sha256') != PARENT_SHA256:
            raise ValueError('Resume must be from this exact T218 Stage 2 recipe')
        runner.load(str(path), load_optimizer=True)
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]['lr']
        start = runner.current_learning_iteration
    else:
        saved = torch.load(str(parent), map_location='cpu')
        if saved.get('iter') != PARENT_ITERATION:
            raise ValueError('T218 parent tensor iteration mismatch')
        policy = runner.alg.actor_critic
        policy.load_state_dict(saved['model_state_dict'], strict=True)
        lr = runner.alg.optimizer.param_groups[0]['lr']
        runner.alg.optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
        runner.alg.state_estimator_optimizer = torch.optim.Adam(policy.state_estimator.parameters(), lr=lr)
        runner.current_learning_iteration = runner.it = 0
        start = 0
        if runner.alg.optimizer.state or runner.alg.state_estimator_optimizer.state:
            raise ValueError('Weights-only warm-start must rebuild both Adam optimizers')
    runner.parent_checkpoint = {'path': str(parent), 'sha256': PARENT_SHA256,
                                'task': 'f1_walk_stage1', 'iteration': PARENT_ITERATION,
                                'source_task_id': 'TASK_20261211_218'}
    print('[F1 ' + log_tag + '] ' + json.dumps({
        'recipe': recipe, 'parent_task': 'TASK_20261211_218', 'parent_sha256': PARENT_SHA256,
        'parent_iteration': PARENT_ITERATION, 'start_iteration': start, 'budget': ITERATIONS,
        'weights_only_warm_start': not bool(opts.resume_checkpoint),
        'num_envs': env.num_envs, 'seed': ppo.seed, 'policy_dt': env.dt,
        'stride': cfg.env.observation_history_stride, 'cycle_time': cfg.rewards.cycle_time,
        'action_ms': cfg.domain_rand.lag_timesteps_range,
        'feedback_ms': cfg.domain_rand.dof_lag_timesteps_range,
        'delivery_tau_s': cfg.domain_rand.delivery_tau_d,
        'nominal_identification': cfg.env.nominal_identification,
        'heading': cfg.commands.heading_command, 'yaw_hold': cfg.commands.yaw_hold,
        'stand': cfg.commands.gait_time_range['stand'], 'vx': cfg.commands.ranges.lin_vel_x,
        'foot_window': [cfg.rewards.target_feet_height, cfg.rewards.target_feet_height_max],
        'velocity_progress': cfg.env.checkpoint_extra['velocity_progress_bonus'],
        'ankle_penalties': [cfg.rewards.scales.ankle_pitch_soft_lower, cfg.rewards.scales.ankle_motor_margin],
        'initial_std_mean': policy.std.mean().item() if not opts.resume_checkpoint else runner.alg.actor_critic.std.mean().item(),
        'q_des_clamp': False,
    }), flush=True)
    remaining = min(opts.smoke_iterations or opts.segment_updates, max(0, ITERATIONS - start))
    if remaining:
        runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)
    print('[F1 ' + log_tag + '] done', flush=True)


if __name__ == '__main__':
    main()
