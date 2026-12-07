"""Stage two: warm-start from the identified r14 checkpoint and train the ankle limiter.

Owner order (oma-runs/f1-walking-100hz/all-can-see-it.md): two groups, both
warm-started weights-only from the identified r14 model_6000, +2500 updates each,
same seed/envs/save cadence, r14's final pure delay distribution (action 5-40 ms,
joint feedback 0-40 ms, ankle torque LPF 7 ms), no delay curriculum:
  --group A: deployment ankle pitch+roll joint-target limiter + linear projection
             penalty (-1.0 x projected radius, rad), stage-one swing-foot window.
  --group B: A plus the swing-foot clearance window lowered to 2-4 cm.

Loads parent Actor/Critic weights only, rebuilds both optimizers, restarts the
update counter at zero. The parent is verified against
configs/warm_start_stage2_parent.json (sha256 + sidecar keys).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from humanoid.f1_contract import assert_training_admission

TRAINING_ROOT = Path(__file__).resolve().parents[2]
PARENT_FILE = TRAINING_ROOT / 'configs/warm_start_stage2_parent.json'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_parent(checkpoint, record):
    path = Path(checkpoint).expanduser().resolve(strict=True)
    digest = sha256(path)
    if digest != record['sha256']:
        raise ValueError('Parent checkpoint SHA differs from the registered r14 model')
    sidecar = Path(str(path) + '.f1.json')
    meta = json.loads(sidecar.read_text(encoding='utf-8'))
    if meta.get('checkpoint_sha256') != digest:
        raise ValueError('Parent sidecar checkpoint hash mismatch')
    for key, value in record['sidecar'].items():
        if meta.get(key) != value:
            raise ValueError('Parent sidecar mismatch: ' + key)
    return path, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', required=True, choices=('A', 'B', 'C', 'D'),
                        help='A: ankle limiter + penalty; B: A plus 2-4 cm swing window')
    parser.add_argument('--parent-checkpoint',
                        default=str(TRAINING_ROOT / 'assets/warm_start_stage2/model_6000.pt'),
                        help='r14_6000 model_6000.pt with its .f1.json sidecar '
                             '(defaults to the bundled assets/warm_start_stage2 copy)')
    parser.add_argument('--smoke-iterations', type=int, default=0,
                        help='verification only: updates instead of 2500')
    parser.add_argument('--smoke-envs', type=int, default=0,
                        help='verification only: smaller num_envs override')
    options, native_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + native_args

    physical = assert_training_admission()
    if physical.get('profile') != 'stage1_100hz_identified':
        raise ValueError('Select the identified 100 Hz launch configuration')

    import isaacgym  # noqa: F401
    import torch
    from humanoid.envs.f1.f1_stage2_ankle_limit_100hz import (
        BUDGET_BY_GROUP,
        ITERATIONS,
        TASK,
        register_stage2_task,
    )
    from humanoid.utils import get_args

    args = get_args()
    train = physical['training']
    if args.task != TASK:
        raise ValueError('Stage two trains the registered f1_walk_stage2 task only')
    if train['task'] != 'f1_walk_stage1':
        raise ValueError('The identified profile must still describe the stage-one parent')
    if args.resume or args.checkpoint_path:
        raise ValueError('This task warm-starts from the registered r14 checkpoint only')
    for key in ('num_envs', 'seed'):
        override = getattr(args, key)
        if override is not None and override != train[key]:
            if not (options.smoke_envs and key == 'num_envs' and override == options.smoke_envs):
                raise ValueError(f'--{key} must match the identified profile ({train[key]})')
    budget = BUDGET_BY_GROUP[options.group]
    if args.max_iterations is not None and args.max_iterations != budget:
        raise ValueError(f'--max_iterations must match the registered group budget ({budget})')

    registry = register_stage2_task(physical, options.group)
    env, cfg = registry.make_env(name=args.task, args=args)
    dr = cfg.domain_rand
    from math import isclose
    if (not isclose(env.dt, cfg.sim.dt * cfg.control.decimation, rel_tol=1e-7)
            or not dr.enable_delivery
            or dr.delivery_tau_d != physical['delivery']['tau_s']
            or list(dr.lag_timesteps_range) != list(physical['action_and_feedback_delay']['action_steps'])
            or list(dr.dof_lag_timesteps_range) != list(physical['action_and_feedback_delay']['joint_feedback_steps'])):
        raise ValueError('Effective timing or actuator dynamics differ from the identified profile')
    if env.ankle_map is None:
        raise ValueError('Stage two requires the ankle workspace limiter')
    print(f'[F1 stage2] group={options.group} margin={cfg.env.ankle_limit_margin_rad} '
          f'joint_limit={cfg.env.ankle_limit_joint_limit_rad} '
          f'penalty={cfg.rewards.scales.ankle_limit_projection} '
          f'feet_window=({cfg.rewards.target_feet_height},{cfg.rewards.target_feet_height_max}) '
          f'high_lift=({getattr(cfg.rewards, "high_lift_threshold", None)},'
          f'{getattr(cfg.rewards.scales, "high_lift_penalty", 0.0)}) '
          f'contact_timing={getattr(cfg.rewards.scales, "contact_timing_penalty", 0.0)} '
          f'step_events={getattr(cfg.env, "step_event_tracking", False)} '
          f'delay_action={dr.lag_timesteps_range} delay_feedback={dr.dof_lag_timesteps_range}',
          flush=True)

    runner, train_cfg, _ = registry.make_alg_runner(env=env, name=args.task, args=args)

    record = json.loads(PARENT_FILE.read_text(encoding='utf-8'))
    parent_path, parent_meta = verify_parent(options.parent_checkpoint, record)
    saved = torch.load(str(parent_path), map_location='cpu')
    if saved.get('iter') != record['iteration']:
        raise ValueError('Parent tensor iteration differs from the registered r14 model')
    policy = runner.alg.actor_critic
    policy.load_state_dict(saved['model_state_dict'], strict=True)
    learning_rate = runner.alg.optimizer.param_groups[0]['lr']
    runner.alg.optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    runner.alg.state_estimator_optimizer = torch.optim.Adam(
        policy.state_estimator.parameters(), lr=learning_rate)
    runner.current_learning_iteration = 0
    runner.it = 0
    runner.parent_checkpoint = {'path': str(parent_path), 'sha256': record['sha256'],
                                'task': record['task'], 'iteration': record['iteration']}
    print(f'[F1 stage2] parent verified sha256={record["sha256"]} '
          f'task={record["source_task_id"]} iteration={record["iteration"]}', flush=True)

    iterations = options.smoke_iterations or budget
    print(f'[F1 stage2] training {iterations} updates', flush=True)
    runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=False)
    print('[F1 stage2] done', flush=True)


if __name__ == '__main__':
    main()