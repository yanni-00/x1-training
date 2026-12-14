"""Train r14_6000 + 2500 Stage 1 updates: fixed wide delay, nominal identified joints.

GM: gm-run x1-training/humanoid/scripts/train_stage1_r14_safe_100hz.py --task f1_walk_stage1 --headless
"""

import argparse
import json
from pathlib import Path
import sys

TRAINING_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TRAINING_ROOT))

from humanoid.f1_contract import assert_training_admission
from humanoid.f1_stage1_r14_safe_spec import ITERATIONS, PARENT_ITERATION, PARENT_SHA256, RECIPE, TASK
from humanoid.scripts.train_stage2_r14_100hz import verify_r14_parent

PARENT_FILE = TRAINING_ROOT / 'configs/warm_start_stage2_parent.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-checkpoint', default=str(TRAINING_ROOT / 'assets/warm_start_stage2/model_6000.pt'))
    parser.add_argument('--iterations', type=int, default=ITERATIONS)
    parser.add_argument('--resume-checkpoint', default=None)
    parser.add_argument('--smoke-iterations', type=int, default=0)
    parser.add_argument('--smoke-envs', type=int, default=0)
    opts, native = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + native
    if opts.iterations != ITERATIONS:
        raise ValueError('Owner-specified budget is exactly 2500 updates')
    if opts.smoke_iterations < 0 or opts.smoke_envs < 0:
        raise ValueError('Smoke parameters must be nonnegative')
    physical = assert_training_admission()
    record = json.loads(PARENT_FILE.read_text(encoding='utf-8'))
    if record['sha256'] != PARENT_SHA256 or record['iteration'] != PARENT_ITERATION:
        raise ValueError('The bound parent must be r14_6000, never r11')
    parent_path, _ = verify_r14_parent(opts.parent_checkpoint, record)

    import isaacgym  # noqa: F401 -- must precede every torch-dependent import
    import torch
    from humanoid.envs.f1.f1_stage1_r14_safe_100hz import (
        assert_nominal_identification, assert_stage1_r14_safe_values, register_stage1_r14_safe_task,
    )
    from humanoid.f1_contract import verify_checkpoint
    from humanoid.utils import get_args

    args = get_args()
    if args.task != TASK or args.resume or args.checkpoint_path:
        raise ValueError('Use --task f1_walk_stage1 and dedicated parent/resume flags')
    for key in ('num_envs', 'seed'):
        val = getattr(args, key)
        smoke_env_override = key == 'num_envs' and opts.smoke_iterations and val == opts.smoke_envs
        if val is not None and val != physical['training'][key] and not smoke_env_override:
            raise ValueError('Override differs from training contract: ' + key)
    if args.max_iterations is not None and args.max_iterations != ITERATIONS:
        raise ValueError('Native --max_iterations must match 2500-update budget')
    registry = register_stage1_r14_safe_task(physical, ITERATIONS)
    env, cfg = registry.make_env(name=TASK, args=args)
    # Test the actual configuration AFTER identification injection and V3 LPF restoration.
    assert_nominal_identification(cfg, physical)
    effective_envs = cfg.env.num_envs
    runner, ppo, _ = registry.make_alg_runner(env=env, name=TASK, args=args)
    try:
        if opts.smoke_iterations:
            cfg.env.num_envs = physical['training']['num_envs']
        assert_stage1_r14_safe_values(cfg, ppo, ITERATIONS)
    finally:
        cfg.env.num_envs = effective_envs
    if env.ankle_map is not None or env.ankle_margin_map is None:
        raise ValueError('Require measured-pose ankle rewards and no q_des limiter')

    if opts.resume_checkpoint:
        resume, meta = verify_checkpoint(opts.resume_checkpoint, required_task=TASK)
        if meta.get('recipe') != RECIPE or meta.get('parent_sha256') != PARENT_SHA256:
            raise ValueError('Resume recipe/parent mismatch')
        runner.load(str(resume), load_optimizer=True)
        start = runner.current_learning_iteration
        runner.parent_checkpoint = meta['parent']
    else:
        saved = torch.load(str(parent_path), map_location='cpu')
        if saved.get('iter') != PARENT_ITERATION:
            raise ValueError('Parent tensor iter is not 6000')
        policy = runner.alg.actor_critic
        policy.load_state_dict(saved['model_state_dict'], strict=True)
        lr = runner.alg.optimizer.param_groups[0]['lr']
        runner.alg.optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
        runner.alg.state_estimator_optimizer = torch.optim.Adam(policy.state_estimator.parameters(), lr=lr)
        runner.current_learning_iteration = runner.it = 0
        runner.parent_checkpoint = {'path': str(parent_path), 'sha256': record['sha256'],
                                    'task': record['task'], 'iteration': record['iteration']}
        start = 0
    print('[F1 stage1_r14_safe] ' + json.dumps({
        'recipe': RECIPE, 'parent_sha256': PARENT_SHA256, 'budget': ITERATIONS,
        'policy_dt_s': env.dt, 'stride': cfg.env.observation_history_stride,
        'num_envs': env.num_envs, 'seed': ppo.seed, 'start_iteration': start,
        'action_delay_ms': cfg.domain_rand.lag_timesteps_range,
        'feedback_delay_ms': cfg.domain_rand.dof_lag_timesteps_range,
        'delivery_tau_s': cfg.domain_rand.delivery_tau_d,
        'nominal_identification': cfg.env.nominal_identification,
        'stand_time_s': cfg.commands.gait_time_range['stand'],
        'heading': cfg.commands.heading_command, 'yaw_hold': cfg.commands.yaw_hold,
        'lin_vel_x': cfg.commands.ranges.lin_vel_x,
        'feet_window': [cfg.rewards.target_feet_height, cfg.rewards.target_feet_height_max],
        'velocity_progress': cfg.env.checkpoint_extra['velocity_progress_bonus'],
        'q_des_clamp': False,
    }), flush=True)
    remaining = opts.smoke_iterations or max(0, ITERATIONS - start)
    if remaining:
        runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)
    print('[F1 stage1_r14_safe] done', flush=True)


if __name__ == '__main__':
    main()
