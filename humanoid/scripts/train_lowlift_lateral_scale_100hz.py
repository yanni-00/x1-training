"""r19: continue the R18 recipe (cumulative 7500) for +1000 updates.

Single change against r18: the lateral swing-direction reward is multiplied by
min(|vy_cmd| / 0.4, 1), i.e. effective weight 15 at 0.10 m/s and 30 at 0.20 m/s
(base 60 at 0.40 m/s). Everything else (heading off/direct wz, lin_vel_x
[0.1,0.4], window 0.02/0.04, r14 swing reference, raw ankle target into PD,
delays, 7 ms ankle torque LPF) is unchanged. Weights-only warm start from the
r18 model_1500 (iteration 1500, recipe lowlift_recipe_100hz).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from humanoid.f1_contract import assert_training_admission

TRAINING_ROOT = Path(__file__).resolve().parents[2]
PARENT_FILE = TRAINING_ROOT / 'configs/warm_start_r18_parent.json'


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
        raise ValueError('Parent checkpoint SHA differs from the registered r18 model')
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
                        default=str(TRAINING_ROOT / 'assets/warm_start_r18/model_1500.pt'),
                        help='r18 model_1500.pt with its .f1.json sidecar')
    parser.add_argument('--smoke-iterations', type=int, default=0)
    parser.add_argument('--smoke-envs', type=int, default=0)
    options, native_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + native_args

    physical = assert_training_admission()
    if physical.get('profile') != 'stage1_100hz_identified':
        raise ValueError('Select the identified 100 Hz launch configuration')

    import isaacgym  # noqa: F401
    import torch
    from humanoid.envs.f1.f1_lowlift_lateral_scale_100hz import (
        ITERATIONS,
        LATERAL_SCALE,
        LATERAL_SCALE_V_REF,
        RECIPE,
        register_lateral_scale_task,
    )
    from humanoid.envs.f1.f1_lowlift_recipe_100hz import (
        FORWARD_VX_RANGE,
        TARGET_FEET_HEIGHT,
        TARGET_FEET_HEIGHT_MAX,
        TASK,
    )
    from humanoid.utils import get_args

    args = get_args()
    train = physical['training']
    if args.task != TASK:
        raise ValueError('The lateral-scale recipe trains the registered f1_walk_stage2 task only')
    if args.resume or args.checkpoint_path:
        raise ValueError('This task warm-starts from the registered r18 checkpoint only')
    for key in ('num_envs', 'seed'):
        override = getattr(args, key)
        if override is not None and override != train[key]:
            if not (options.smoke_envs and key == 'num_envs' and override == options.smoke_envs):
                raise ValueError(f'--{key} must match the identified profile ({train[key]})')
    if args.max_iterations is not None and args.max_iterations != ITERATIONS:
        raise ValueError(f'--max_iterations must match the registered budget ({ITERATIONS})')

    registry = register_lateral_scale_task(physical)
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
        raise ValueError('Forward sampling must stay at [0.1, 0.4] m/s')
    if (cfg.rewards.target_feet_height, cfg.rewards.target_feet_height_max) != (
            TARGET_FEET_HEIGHT, TARGET_FEET_HEIGHT_MAX):
        raise ValueError('Recipe swing window must stay at 0.02/0.04 m')
    if getattr(env.cfg.env, 'recipe', None) != RECIPE:
        raise ValueError('Effective recipe marker mismatch')
    if not getattr(cfg.env, 'lateral_swing_scale', False):
        raise ValueError('Lateral swing scaling flag missing')
    if float(getattr(cfg.env, 'lateral_swing_scale_ref', -1)) != LATERAL_SCALE_V_REF:
        raise ValueError('Lateral swing scaling reference must be 0.4 m/s')
    if getattr(env, 'ankle_map', None) is not None or hasattr(env, '_ankle_scaled_action_constrain'):
        raise ValueError('Recipe trains WITHOUT the ankle workspace limiter')
    print(f'[F1 lateral-scale] recipe={RECIPE} heading=False yaw_hold=False '
          f'lin_vel_x={list(cfg.commands.ranges.lin_vel_x)} '
          f'feet_window=({cfg.rewards.target_feet_height},{cfg.rewards.target_feet_height_max}) '
          f'lateral_swing_scale={LATERAL_SCALE} '
          f'delay_action={dr.lag_timesteps_range} delay_feedback={dr.dof_lag_timesteps_range}',
          flush=True)

    runner, train_cfg, _ = registry.make_alg_runner(env=env, name=args.task, args=args)

    record = json.loads(PARENT_FILE.read_text(encoding='utf-8'))
    parent_path, parent_meta = verify_parent(options.parent_checkpoint, record)
    if parent_meta.get('recipe') != 'lowlift_recipe_100hz':
        raise ValueError('Parent must be the r18 low-lift recipe model')
    saved = torch.load(str(parent_path), map_location='cpu')
    if saved.get('iter') != record['iteration']:
        raise ValueError('Parent tensor iteration differs from the registered r18 model')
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
    print(f'[F1 lateral-scale] parent verified sha256={record["sha256"]} '
          f'task={record["task"]} iteration={record["iteration"]}', flush=True)

    iterations = options.smoke_iterations or ITERATIONS
    print(f'[F1 lateral-scale] training {iterations} updates', flush=True)
    runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=False)
    print('[F1 lateral-scale] done', flush=True)


if __name__ == '__main__':
    main()