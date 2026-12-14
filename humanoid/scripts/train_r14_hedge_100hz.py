"""Common entry for the explicitly authorized r14 A/B continuation tracks."""

import argparse
import json
from pathlib import Path
import sys

TRAINING_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TRAINING_ROOT))
from humanoid.f1_contract import assert_training_admission
from humanoid.f1_r14_hedge_spec import PARENT_ITERATION, PARENT_SHA256, TOTAL_UPDATES, TRACKS
from humanoid.scripts.train_stage2_r14_100hz import sha256, verify_r14_parent


def restore_training_state(runner, path, metadata):
    """Restore both Adam optimizers and completed-update count, including adaptive LR."""
    import torch
    saved = torch.load(str(path), map_location='cpu')
    required = ('model_state_dict', 'optimizer_state_dict', 'es_optimizer_state_dict', 'iter')
    if any(k not in saved for k in required) or saved['iter'] != metadata['iteration']:
        raise ValueError('Resume requires a complete training checkpoint with matching iteration')
    if not saved['optimizer_state_dict']['state'] or not saved['es_optimizer_state_dict']['param_groups']:
        raise ValueError('Resume checkpoint has no main Adam moments or estimator optimizer groups')
    # Original DHPPO steps only the main optimizer (including estimator parameters).
    # The separately serialized estimator optimizer therefore legitimately has no moments.
    runner.load(str(path), load_optimizer=True)
    runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]['lr']
    if runner.current_learning_iteration != saved['iter']:
        raise ValueError('Runner did not restore completed-update count')
    return saved['iter']


def main(track):
    spec = TRACKS[track]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-checkpoint', default=str(TRAINING_ROOT / 'assets/warm_start_stage2/model_6000.pt'))
    parser.add_argument('--end-iteration', type=int, default=TOTAL_UPDATES,
                        help='Natural segment endpoint; total recipe budget remains 2500')
    parser.add_argument('--resume-checkpoint')
    parser.add_argument('--resume-sha256')
    parser.add_argument('--resume-iteration', type=int)
    parser.add_argument('--smoke-iterations', type=int, default=0)
    parser.add_argument('--smoke-envs', type=int, default=0)
    opts, native = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + native
    if not 0 < opts.end_iteration <= TOTAL_UPDATES:
        raise ValueError('Segment endpoint must be in (0, 2500]')
    if opts.smoke_iterations < 0 or opts.smoke_envs < 0:
        raise ValueError('Smoke arguments must be nonnegative')
    if opts.resume_checkpoint and not (opts.resume_sha256 and opts.resume_iteration):
        raise ValueError('Resume requires explicit checkpoint SHA256 and completed iteration')
    physical = assert_training_admission()
    record = json.loads((TRAINING_ROOT / 'configs/warm_start_stage2_parent.json').read_text(encoding='utf-8'))
    if record['sha256'] != PARENT_SHA256 or record['iteration'] != PARENT_ITERATION:
        raise ValueError('Only the verified r14_6000 parent is allowed')
    parent, _ = verify_r14_parent(opts.parent_checkpoint, record)

    import isaacgym  # noqa: F401 -- before torch and every environment import
    import torch
    from humanoid.envs.f1.f1_r14_hedge_100hz import assert_hedge_values, register_hedge_task
    from humanoid.envs.f1.f1_stage1_r14_safe_100hz import assert_nominal_identification
    from humanoid.f1_contract import verify_checkpoint
    from humanoid.utils import get_args

    args = get_args()
    if args.task != spec['task'] or args.resume or args.checkpoint_path:
        raise ValueError('Use the track-specific task and dedicated resume arguments')
    for key in ('num_envs', 'seed'):
        value = getattr(args, key)
        smoke_override = key == 'num_envs' and opts.smoke_iterations and value == opts.smoke_envs
        if value is not None and value != physical['training'][key] and not smoke_override:
            raise ValueError('Training contract override rejected: ' + key)
    if args.max_iterations is not None and args.max_iterations != TOTAL_UPDATES:
        raise ValueError('Total recipe budget must stay at 2500')
    registry = register_hedge_task(physical, track)
    env, cfg = registry.make_env(name=args.task, args=args)
    assert_nominal_identification(cfg, physical, delivery_tau_s=spec['tau_s'])
    runner, ppo, _ = registry.make_alg_runner(env=env, name=args.task, args=args)
    assert_hedge_values(track, cfg, ppo)
    if env.ankle_map is not None or env.ankle_margin_map is None:
        raise ValueError('Require actual-pose rewards with no ankle target clamp')
    root_parent = {'path': str(parent), 'sha256': PARENT_SHA256,
                   'task': record['task'], 'iteration': PARENT_ITERATION}
    if opts.resume_checkpoint:
        path, meta = verify_checkpoint(opts.resume_checkpoint, required_task=spec['task'],
                                       required_iteration=opts.resume_iteration)
        if (sha256(path) != opts.resume_sha256 or meta.get('recipe') != spec['recipe']
                or meta.get('parent_sha256') != PARENT_SHA256
                or meta.get('final_delay_action_ms') != spec['action_ms']
                or meta.get('final_delay_feedback_ms') != spec['feedback_ms']
                or meta.get('delivery_tau_s_override') != spec['tau_s']):
            raise ValueError('Resume binding differs from this exact recipe')
        start = restore_training_state(runner, path, meta)
        cfg.env.checkpoint_extra['continuation_checkpoint'] = {
            'sha256': opts.resume_sha256, 'completed_updates': start,
            'optimizer_restored': True, 'state_estimator_optimizer_restored': True,
            'environment_reset_on_resume': True,
        }
    else:
        saved = torch.load(str(parent), map_location='cpu')
        if saved.get('iter') != PARENT_ITERATION:
            raise ValueError('Wrong parent tensor iteration')
        policy = runner.alg.actor_critic
        policy.load_state_dict(saved['model_state_dict'], strict=True)
        lr = runner.alg.optimizer.param_groups[0]['lr']
        runner.alg.optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
        runner.alg.state_estimator_optimizer = torch.optim.Adam(policy.state_estimator.parameters(), lr=lr)
        runner.current_learning_iteration = runner.it = 0
        start = 0
    if start >= opts.end_iteration:
        raise ValueError('Segment endpoint must exceed restored completed updates')
    runner.parent_checkpoint = root_parent
    remaining = min(opts.smoke_iterations or TOTAL_UPDATES, opts.end_iteration - start)
    cfg.env.checkpoint_extra['segment_start_update'] = start
    cfg.env.checkpoint_extra['segment_end_update'] = start + remaining
    print('[F1 r14 hedge] ' + json.dumps({
        'track': track, 'recipe': spec['recipe'], 'parent_sha256': PARENT_SHA256,
        'start_update': start, 'end_update': start + remaining, 'total_budget': TOTAL_UPDATES,
        'optimizer_restored': bool(opts.resume_checkpoint), 'num_envs': env.num_envs,
        'policy_dt': env.dt, 'stride': cfg.env.observation_history_stride,
        'action_ms': cfg.domain_rand.lag_timesteps_range,
        'feedback_ms': cfg.domain_rand.dof_lag_timesteps_range,
        'delivery_tau_s': cfg.domain_rand.delivery_tau_d,
        'nominal_identification': cfg.env.nominal_identification,
        'heading': cfg.commands.heading_command, 'yaw_hold': cfg.commands.yaw_hold,
        'vx': cfg.commands.ranges.lin_vel_x,
        'foot_window': [cfg.rewards.target_feet_height, cfg.rewards.target_feet_height_max],
        'forward_bonus': cfg.rewards.forward_progress_bonus_scale,
        'lateral_bonus': cfg.rewards.lateral_progress_bonus_scale,
        'ankle_penalties': [cfg.rewards.scales.ankle_pitch_soft_lower, cfg.rewards.scales.ankle_motor_margin],
        'q_des_clamp': False,
    }), flush=True)
    runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)
    print('[F1 r14 hedge] done track=' + track, flush=True)


if __name__ == '__main__':
    raise SystemExit('Use a track-specific wrapper')
