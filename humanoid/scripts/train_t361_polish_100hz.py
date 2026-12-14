"""T361 weights-only polish A/B. 1500 updates, unchanged delay and physics."""
import argparse
import json
from pathlib import Path
import sys
TRAINING_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TRAINING_ROOT))
from humanoid.f1_contract import assert_training_admission, sha256
from humanoid.f1_t361_polish_spec import ITERATIONS, PARENT_ITERATION, PARENT_SHA256, TASK
PARENT_FILE = TRAINING_ROOT / 'configs/warm_start_t361_parent.json'

def resolve_checkpoint_path(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else TRAINING_ROOT / path).resolve(strict=True)

def verify_t361_parent(checkpoint, record):
    from humanoid.f1_contract import verify_checkpoint
    path, meta = verify_checkpoint(resolve_checkpoint_path(checkpoint), required_task=TASK, required_iteration=PARENT_ITERATION)
    if sha256(path) != PARENT_SHA256 or record['sha256'] != PARENT_SHA256:
        raise ValueError('T361 checkpoint SHA mismatch')
    if any(meta.get(k) != v for k, v in record['sidecar'].items()):
        raise ValueError('T361 sidecar mismatch')
    return path, meta

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', required=True, choices=['A', 'B'])
    parser.add_argument('--parent-checkpoint', default='assets/warm_start_t361/model_2000.pt')
    parser.add_argument('--resume-checkpoint', default=None)
    parser.add_argument('--smoke-iterations', type=int, default=0)
    parser.add_argument('--smoke-envs', type=int, default=0)
    opts, native = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + native
    recipe = 'stage2_t361_polish_' + opts.group.lower() + '_100hz'
    log_tag = recipe
    physical = assert_training_admission()
    record = json.loads(PARENT_FILE.read_text())
    parent, _ = verify_t361_parent(opts.parent_checkpoint, record)
    import isaacgym  # noqa: F401 -- before torch and all environment imports
    import torch
    from humanoid.envs.f1.f1_t361_polish_100hz import register_polish_task, polish_configs
    register_task = lambda physical: register_polish_task(physical, opts.group)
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
    expected_cfg, expected_ppo = polish_configs(physical, opts.group)
    if cfg.env.recipe != expected_cfg.env.recipe or ppo.runner.max_iterations != ITERATIONS:
        raise ValueError('Effective polish recipe or budget mismatch')
    if env.ankle_map is not None or env.ankle_margin_map is None:
        raise ValueError('Require measured ankle rewards without q_des limiting')

    if opts.resume_checkpoint:
        path, meta = verify_checkpoint(resolve_checkpoint_path(opts.resume_checkpoint), required_task=TASK)
        if meta.get('recipe') != recipe or meta.get('parent_sha256') != PARENT_SHA256:
            raise ValueError('Resume must be from this exact T361 Stage 2 recipe')
        runner.load(str(path), load_optimizer=True)
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]['lr']
        start = runner.current_learning_iteration
    else:
        saved = torch.load(str(parent), map_location='cpu')
        if saved.get('iter') != PARENT_ITERATION:
            raise ValueError('T361 parent tensor iteration mismatch')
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
                                'task': 'f1_walk_stage2', 'iteration': PARENT_ITERATION,
                                'source_task_id': 'TASK_20261211_361'}
    print('[F1 polish] ' + json.dumps({
        'recipe': recipe, 'parent_task': 'TASK_20261211_361', 'parent_sha256': PARENT_SHA256,
        'parent_iteration': PARENT_ITERATION, 'start_iteration': start, 'budget': ITERATIONS,
        'weights_only_warm_start': not bool(opts.resume_checkpoint),
        'num_envs': env.num_envs, 'seed': ppo.seed, 'policy_dt': env.dt,
        'stride': cfg.env.observation_history_stride,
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
        'q_des_clamp': False, 'group': opts.group, 'reward_override': cfg.env.checkpoint_extra['reward_override'],
    }), flush=True)
    remaining = min(opts.smoke_iterations or ITERATIONS, max(0, ITERATIONS - start))
    if remaining:
        runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)
    print('[F1 polish] done', flush=True)


if __name__ == '__main__':
    main()
