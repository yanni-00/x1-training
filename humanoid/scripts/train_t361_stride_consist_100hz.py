"""T361 model_2000 -> Plan A stride-consistency polish, 1500 updates, [5,30]/[0,30]+7 ms.

Weights-only warm-start with rebuilt dual Adam optimizers; relative checkpoint paths
are resolved against TRAINING_ROOT (including under gm-run).
"""

import argparse
import json
from pathlib import Path
import sys

TRAINING_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TRAINING_ROOT))
from humanoid.f1_contract import assert_training_admission, sha256
import isaacgym  # noqa: F401,E402 -- must precede the spec import (spec imports torch)
from humanoid.f1_t361_stride_consist_spec import (
    ITERATIONS,
    PARENT_ITERATION,
    PARENT_SHA256,
    PARENT_SOURCE_TASK_ID,
    RECIPE,
    TASK,
)

PARENT_FILE = TRAINING_ROOT / 'configs/warm_start_t361_parent.json'


def resolve_checkpoint_path(path):
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = TRAINING_ROOT / path
    return path.resolve(strict=True)


def verify_t361_parent(checkpoint, record):
    from humanoid.f1_contract import verify_checkpoint
    if record.get('sha256') != PARENT_SHA256 or record.get('iteration') != PARENT_ITERATION:
        raise ValueError('Manifest must bind the exact T361 model_2000.pt')
    path = resolve_checkpoint_path(checkpoint)
    if sha256(path) != PARENT_SHA256:
        raise ValueError('T361 parent checkpoint SHA256 mismatch')
    path, meta = verify_checkpoint(path, required_task='f1_walk_stage2', required_iteration=PARENT_ITERATION)
    for key, value in record['sidecar'].items():
        if meta.get(key) != value:
            raise ValueError('T361 parent sidecar mismatch: ' + key)
    return path, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-checkpoint', default='assets/warm_start_t361/model_2000.pt')
    parser.add_argument('--resume-checkpoint', default=None)
    parser.add_argument('--smoke-iterations', type=int, default=0)
    parser.add_argument('--smoke-envs', type=int, default=0)
    opts, native = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + native
    if opts.smoke_iterations < 0 or opts.smoke_envs < 0:
        raise ValueError('Smoke arguments must be nonnegative')

    physical = assert_training_admission()
    record = json.loads(PARENT_FILE.read_text(encoding='utf-8'))
    parent, _ = verify_t361_parent(opts.parent_checkpoint, record)

    import torch  # isaacgym already imported at module scope
    from humanoid.envs.f1.f1_stage1_r14_safe_100hz import assert_nominal_identification
    from humanoid.envs.f1.f1_t361_stride_consist_100hz import (
        assert_t361_stride_consist_values,
        register_t361_stride_consist_task,
    )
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
        raise ValueError('Plan A budget is 1500 updates')

    registry = register_t361_stride_consist_task(physical)
    env, cfg = registry.make_env(name=TASK, args=args)
    assert_nominal_identification(cfg, physical, delivery_tau_s=0.007)
    runner, ppo, _ = registry.make_alg_runner(env=env, name=TASK, args=args)
    assert_t361_stride_consist_values(cfg, ppo)
    if env.ankle_map is not None or env.ankle_margin_map is None:
        raise ValueError('Require measured ankle rewards without q_des limiting')

    if opts.resume_checkpoint:
        path, meta = verify_checkpoint(resolve_checkpoint_path(opts.resume_checkpoint), required_task=TASK)
        if meta.get('recipe') != RECIPE or meta.get('parent_sha256') != PARENT_SHA256:
            raise ValueError('Resume must be from this exact T361 Plan A recipe')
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

    runner.parent_checkpoint = {
        'path': str(parent),
        'sha256': PARENT_SHA256,
        'task': TASK,
        'iteration': PARENT_ITERATION,
        'source_task_id': PARENT_SOURCE_TASK_ID,
    }
    print('[F1 stride_consist] ' + json.dumps({
        'recipe': RECIPE,
        'parent_task': PARENT_SOURCE_TASK_ID,
        'parent_sha256': PARENT_SHA256,
        'parent_iteration': PARENT_ITERATION,
        'start_iteration': start,
        'budget': ITERATIONS,
        'weights_only_warm_start': not bool(opts.resume_checkpoint),
        'num_envs': env.num_envs,
        'seed': ppo.seed,
        'policy_dt': env.dt,
        'action_ms': cfg.domain_rand.lag_timesteps_range,
        'feedback_ms': cfg.domain_rand.dof_lag_timesteps_range,
        'delivery_tau_s': cfg.domain_rand.delivery_tau_d,
        'orientation': cfg.rewards.scales.orientation,
        'vel_mismatch_exp': cfg.rewards.scales.vel_mismatch_exp,
        'stride_consistency': cfg.env.checkpoint_extra['stride_consistency'],
        'forward_vel_smooth': cfg.env.checkpoint_extra['forward_vel_smooth'],
        'ankle_penalties': [cfg.rewards.scales.ankle_pitch_soft_lower, cfg.rewards.scales.ankle_motor_margin],
        'initial_std_mean': runner.alg.actor_critic.std.mean().item(),
        'q_des_clamp': False,
    }), flush=True)

    remaining = min(opts.smoke_iterations or ITERATIONS, max(0, ITERATIONS - start))
    if remaining:
        runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)
    print('[F1 stride_consist] done', flush=True)


if __name__ == '__main__':
    main()
