"""Replay an explicit, provenance-checked F1 checkpoint; no latest/X1 fallback."""
from humanoid.f1_contract import assert_run_admission, verify_checkpoint


def main():
    physical = assert_run_admission('evaluation')
    import isaacgym  # noqa: F401
    import torch
    from humanoid.envs import task_registry
    from humanoid.utils import get_args

    args = get_args()
    if not args.checkpoint_path:
        raise ValueError('Replay requires --checkpoint_path for a checkpoint produced by this F1 loop')
    path, metadata = verify_checkpoint(args.checkpoint_path, required_task=args.task)
    stage2_group = None
    if args.task == 'f1_walk_stage2':
        from humanoid.envs.f1.f1_stage2_ankle_limit_100hz import register_stage2_task
        group = getattr(args, 'group', None) or metadata.get('stage2_group')
        if group not in ('A', 'B', 'C', 'D') or metadata.get('stage2_group') != group:
            raise ValueError('Stage-2 checkpoint group mismatch with --group/sidecar')
        if physical.get('profile') != 'stage1_100hz_identified' or metadata['identification_sha256'] is None:
            raise ValueError('Stage-2 replay requires the identified 100 Hz profile')
        register_stage2_task(physical, group)
        stage2_group = group
    elif physical.get('profile') == 'stage1_100hz_identified':
        from humanoid.envs.f1.f1_identified_100hz import register_identified_task
        if args.task != physical['training']['task'] or metadata['identification_sha256'] is None:
            raise ValueError('Replay requires a checkpoint for the identified 100 Hz profile')
        register_identified_task(physical)
    env_cfg, train_cfg = task_registry.get_cfgs(args.task)
    env_cfg.env.execution_mode = 'evaluation'
    env_cfg.env.num_envs = 1
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.push_robots = False
    # Identified actuator parameters use their nominal values during play.
    env_cfg.env.nominal_identification = True
    if stage2_group is not None:
        # Q3 play configuration: both pure delays off, ankle torque LPF retained.
        env_cfg.domain_rand.add_lag = False
        env_cfg.domain_rand.add_dof_lag = False
    args.num_envs = 1
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    train_cfg.runner.resume = False
    runner, _, _ = task_registry.make_alg_runner(env=env, name=args.task, args=args,
                                                train_cfg=train_cfg, log_root=None)
    runner.load(str(path), load_optimizer=False)
    policy = runner.get_inference_policy(device=env.device)
    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(env.max_episode_length):
            obs, _, _, _, _ = env.step(policy(obs))
    if stage2_group is not None:
        output = path.parent / f'ankle_targets_{stage2_group}.csv'
        env.dump_ankle_log(output)
        print(f'[F1 stage2 replay] group={stage2_group} ankle targets -> {output}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(f'F1 replay blocked: {error}')
