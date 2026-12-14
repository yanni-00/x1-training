"""r18 recipe: r14_6000 low-lift continuation (owner 2026-12-07 plan).

Weights-only warm start from the identified r14 checkpoint, +1500 updates:
heading_command=False / yaw_hold=False (raw wz, matches deployment X mode),
forward sampling lin_vel_x=[0.1,0.4] with explicit walk_sagittal segments,
swing clearance window 0.02/0.04 m, cycle_time 0.7 s and the r14 swing
reference; r14 PD path with the raw ankle target entering PD (no ankle
workspace limiter in training); r14 rewards/dynamics/delays/LPF unchanged.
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
    parser.add_argument('--parent-checkpoint',
                        default=str(TRAINING_ROOT / 'assets/warm_start_stage2/model_6000.pt'),
                        help='r14_6000 model_6000.pt with its .f1.json sidecar')
    parser.add_argument('--smoke-iterations', type=int, default=0)
    parser.add_argument('--smoke-envs', type=int, default=0)
    options, native_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + native_args

    physical = assert_training_admission()
    if physical.get('profile') != 'stage1_100hz_identified':
        raise ValueError('Select the identified 100 Hz launch configuration')

    import isaacgym  # noqa: F401
    import torch
    from humanoid.envs.f1.f1_lowlift_recipe_100hz import (
        FORWARD_VX_RANGE,
        ITERATIONS,
        TASK,
        TARGET_FEET_HEIGHT,
        TARGET_FEET_HEIGHT_MAX,
        register_recipe_task,
    )
    from humanoid.utils import get_args

    args = get_args()
    train = physical['training']
    if args.task != TASK:
        raise ValueError('The recipe trains the registered f1_walk_stage2 task only')
    if train['task'] != 'f1_walk_stage1':
        raise ValueError('The identified profile must still describe the stage-one parent')
    if args.resume or args.checkpoint_path:
        raise ValueError('This recipe warm-starts from the registered r14 checkpoint only')
    for key in ('num_envs', 'seed'):
        override = getattr(args, key)
        if override is not None and override != train[key]:
            if not (options.smoke_envs and key == 'num_envs' and override == options.smoke_envs):
                raise ValueError(f'--{key} must match the identified profile ({train[key]})')
    if args.max_iterations is not None and args.max_iterations != ITERATIONS:
        raise ValueError(f'--max_iterations must match the registered budget ({ITERATIONS})')

    registry = register_recipe_task(physical)
    env, cfg = registry.make_env(name=args.task, args=args)
    dr = cfg.domain_rand
    from math import isclose
    if (not isclose(env.dt, cfg.sim.dt * cfg.control.decimation, rel_tol=1e-7)
            or not dr.enable_delivery
            or dr.delivery_tau_d != physical['delivery']['tau_s']
            or list(dr.lag_timesteps_range) != list(physical['action_and_feedback_delay']['action_steps'])
            or list(dr.dof_lag_timesteps_range) != list(physical['action_and_feedback_delay']['joint_feedback_steps'])):
        raise ValueError('Effective timing or actuator dynamics differ from the identified profile')
    if cfg.commands.heading_command or cfg.commands.yaw_hold:
        raise ValueError('Recipe requires direct wz commands (heading/yaw_hold off)')
    if list(cfg.commands.ranges.lin_vel_x) != FORWARD_VX_RANGE:
        raise ValueError('Recipe forward sampling must stay at [0.1, 0.4] m/s')
    if (cfg.rewards.target_feet_height, cfg.rewards.target_feet_height_max) != (
            TARGET_FEET_HEIGHT, TARGET_FEET_HEIGHT_MAX):
        raise ValueError('Recipe swing window must stay at 0.02/0.04 m')
    if getattr(env, 'ankle_map', None) is not None or hasattr(env, '_ankle_scaled_action_constrain'):
        raise ValueError('Recipe trains WITHOUT the ankle workspace limiter')
    print(f'[F1 recipe] heading={cfg.commands.heading_command} yaw_hold={cfg.commands.yaw_hold} '
          f'lin_vel_x={list(cfg.commands.ranges.lin_vel_x)} '
          f'feet_window=({cfg.rewards.target_feet_height},{cfg.rewards.target_feet_height_max}) '
          f'cycle={cfg.rewards.cycle_time} ankle_limiter=disabled '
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
    print(f'[F1 recipe] parent verified sha256={record["sha256"]} '
          f'task={record["source_task_id"]} iteration={record["iteration"]}', flush=True)

    iterations = options.smoke_iterations or ITERATIONS
    print(f'[F1 recipe] training {iterations} updates', flush=True)
    runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=False)
    print('[F1 recipe] done', flush=True)


if __name__ == '__main__':
    main()