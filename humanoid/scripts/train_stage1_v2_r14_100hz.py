"""Stage1 v2 configuration from r14_6000, four 625-update low-delay stages."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from humanoid.f1_contract import assert_training_admission
from humanoid.f1_stage1_v2_spec import DELAY_SEGMENTS, RECIPE, TASK
from humanoid.scripts.train_stage1_v2_100hz import set_delay_ranges
from humanoid.scripts.train_stage2_r14_100hz import verify_r14_parent

SEGMENT_UPDATES = 625
BUDGET = SEGMENT_UPDATES * len(DELAY_SEGMENTS)
EXPERIMENT = 'f1_walk_stage1_v2_r14_lowdelay_100hz'


def configure(physical):
    from humanoid.envs.f1.f1_stage1_v2_100hz import register_stage1_v2_task
    registry = register_stage1_v2_task(physical, segment_iterations=SEGMENT_UPDATES)
    cfg, ppo = registry.get_cfgs(TASK)
    cfg.env.checkpoint_extra.update(
        init='warm_start_r14_6000', parent_iteration=6000,
        parent_cumulative_iterations=6000, cumulative_updates=6000 + BUDGET,
        comparison='stage1_v2_9000 configuration, r14 parent, 4x625 updates')
    ppo.runner.experiment_name = EXPERIMENT
    return registry, cfg, ppo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-checkpoint', default=str(ROOT / 'assets/warm_start_stage2/model_6000.pt'))
    parser.add_argument('--smoke-iterations', type=int, default=0)
    parser.add_argument('--smoke-envs', type=int, default=0)
    options, native = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + native
    physical = assert_training_admission()
    record = json.loads((ROOT / 'configs/warm_start_stage2_parent.json').read_text(encoding='utf-8'))
    parent, _ = verify_r14_parent(options.parent_checkpoint, record)

    import isaacgym  # noqa: F401 -- before torch
    import torch
    from humanoid.envs import task_registry  # noqa: F401 -- initialize before utils
    from humanoid.utils import get_args

    args = get_args()
    if args.task != TASK or args.resume or args.checkpoint_path:
        raise ValueError('Use f1_walk_stage1 and the verified warm-start parent')
    if args.max_iterations is not None and args.max_iterations != BUDGET:
        raise ValueError('Expected 2500 additional updates')
    for key in ('num_envs', 'seed'):
        value = getattr(args, key)
        expected = physical['training'][key]
        if value is not None and value != expected:
            if not (key == 'num_envs' and value == options.smoke_envs):
                raise ValueError(f'Expected {key}={expected}')

    registry, cfg, ppo = configure(physical)
    env, cfg = registry.make_env(name=TASK, args=args, env_cfg=cfg)
    dr = cfg.domain_rand
    if (not (dr.add_lag and dr.add_dof_lag and dr.enable_delivery)
            or abs(dr.delivery_tau_d - 0.002) > 1e-12
            or list(dr.lag_timesteps_range) != [2, 12]
            or list(dr.dof_lag_timesteps_range) != [0, 10]
            or env.ankle_map is not None or env.ankle_margin_map is None):
        raise ValueError('Effective Stage1 v2 low-delay configuration mismatch')
    runner, _, _ = registry.make_alg_runner(env=env, name=TASK, args=args, train_cfg=ppo)
    saved = torch.load(str(parent), map_location='cpu')
    if saved.get('iter') != 6000:
        raise ValueError('Parent tensor iteration mismatch')
    policy = runner.alg.actor_critic
    policy.load_state_dict(saved['model_state_dict'], strict=True)
    learning_rate = runner.alg.optimizer.param_groups[0]['lr']
    runner.alg.optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    runner.alg.state_estimator_optimizer = torch.optim.Adam(policy.state_estimator.parameters(), lr=learning_rate)
    runner.current_learning_iteration = 0
    runner.it = 0
    runner.parent_checkpoint = {'path': str(parent), 'sha256': record['sha256'],
                                'task': record['task'], 'iteration': 6000}
    print(f'[F1 r14_lowdelay] parent_sha={record["sha256"]} budget={BUDGET} '
          f'recipe={RECIPE} tau={dr.delivery_tau_d} heading={cfg.commands.heading_command} '
          f'vx={cfg.commands.ranges.lin_vel_x} '
          f'feet_window={[cfg.rewards.target_feet_height, cfg.rewards.target_feet_height_max]}', flush=True)
    for segment in DELAY_SEGMENTS:
        set_delay_ranges(env, segment['action_ms'], segment['feedback_ms'])
        updates = options.smoke_iterations or SEGMENT_UPDATES
        print(f'[F1 r14_lowdelay] {segment["name"]} action={segment["action_ms"]} '
              f'feedback={segment["feedback_ms"]} updates={updates}', flush=True)
        runner.learn(num_learning_iterations=updates, init_at_random_ep_len=False)
    print('[F1 r14_lowdelay] done', flush=True)


if __name__ == '__main__':
    main()
