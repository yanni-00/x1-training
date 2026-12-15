"""Q3 acceptance replay for a stage-2 (A/B) checkpoint; never learns.

Same protocol files as the r14 Q3 acceptance (r14's main-protocol, diag-4case and
transitions JSONs with the A/B checkpoint fields updated). Pass all three files
in one run so the six registered gates can be evaluated over the full nine-case
list; a missing case marks its gate ``incomplete`` rather than passing 0/0.

  * --lag-mode play (default): both pure delays OFF, identified dynamics and the
    7 ms ankle torque low-pass kept (exactly the r14 Q3 play configuration).
  * --lag-mode train: both pure delays ON and sampled per episode from the
    training ranges; the sampled steps are recorded per case. Separate output.

Artifacts per case: <case>_joints.csv (100 Hz feedback, foot height, touchdown/
liftoff events, and the ankle target trace: raw target, limited PD target,
measured joint angle, true map boundary and support flags), <case>.mp4 (unless
--no-video) and replay_cases.json. metrics.json carries the six registered Q3
gates plus the ankle workspace block: PD-target compliance rate, raw-target
support rate, margin-triggered projection rate, projection magnitude and
feedback margin per side (margin measured against the true workspace boundary,
not the 0.07 rad limiter band).
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

PROJECTION_TOL = 1e-12
STEP_EVENT_COLUMNS = ('step_td_l', 'step_td_r', 'step_chatter_l', 'step_chatter_r',
                      'step_early_l', 'step_early_r', 'step_length_l', 'step_length_r',
                      'swing_peak_l', 'swing_peak_r')
ANKLE_TRACE_COLUMNS = (
    'ankle_raw_left_pitch', 'ankle_raw_left_roll',
    'ankle_raw_right_pitch', 'ankle_raw_right_roll',
    'ankle_pd_left_pitch', 'ankle_pd_left_roll',
    'ankle_pd_right_pitch', 'ankle_pd_right_roll',
    'ankle_actual_left_pitch', 'ankle_actual_left_roll',
    'ankle_actual_right_pitch', 'ankle_actual_right_roll',
    'boundary_limited_left', 'boundary_limited_right',
    'boundary_actual_left', 'boundary_actual_right',
    'supports_raw_left', 'supports_raw_right',
    'supports_pd_left', 'supports_pd_right')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def segment_windows(case):
    windows = []
    start = 0.0
    for segment in case['segments']:
        windows.append((start, start + segment['duration_s'], segment))
        start += segment['duration_s']
    return windows


def mean(values):
    return sum(values) / len(values) if values else float('nan')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--protocol', required=True, nargs='+',
                        help='one or more r14 Q3 protocol files; cases are merged so the '
                             'full registered gate set can be evaluated in one run')
    parser.add_argument('--output', required=True)
    parser.add_argument('--group', default=None, choices=('A', 'B', 'C', 'D'),
                        help='defaults to the checkpoint sidecar stage2_group')
    parser.add_argument('--lag-mode', default='play', choices=('play', 'train'))
    parser.add_argument('--recipe', default='stage2',
                        choices=('stage2', 'lift', 'r14', 'lift_scale', 'pitch_floor', 'stage1_v2', 'stage1_v3', 'stage1_r14_safe', 'stage1_r14_midlag', 'stage2_r14_nominal_mild', 'stage2_from_t218', 'stage2_from_t218_lag25', 's1_midband', 's2_cycle58', 'stage2_v2', 'stage2_v3', 'stage2_r14', 'r18_ankle_safe'),
                        help='stage2 = ankle-limiter groups; lift = r18 low-lift recipe; '
                             'r14 = stage-one reference; lift_scale = r19 lateral-scale; '
                             'pitch_floor = r20 A; stage1_v2/v3 = stage-one v2/v3; '
                             'stage2_v2/v3 = stage-two v2/v3; stage2_r14 = r14_6000 stage-two; '
                             'r18_ankle_safe = r18_7500 ankle-safe minimal-delta continuation')
    parser.add_argument('--case', default=None, help='comma-separated subset')
    parser.add_argument('--no-video', action='store_true')
    options, native_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + native_args

    training_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(training_root))
    protocols = [json.loads(Path(path).read_text(encoding='utf-8'))
                 for path in options.protocol]
    for item in protocols:
        if item.get('policy_hz') != 100:
            raise ValueError('Q3 protocols are bound to the 100 Hz policy period')
        if item.get('policy_class', 'ActorCriticF1Equivariant') != 'ActorCriticF1Equivariant':
            raise ValueError('Q3 protocols require the mirror-equivariant actor')
        if 'checkpoint_sha256' not in item:
            raise ValueError('Every Q3 protocol must bind a checkpoint SHA')
    checkpoint_path = Path(options.checkpoint).resolve(strict=True)
    expected_sha = sha(checkpoint_path)
    if any(item['checkpoint_sha256'] != expected_sha for item in protocols):
        raise ValueError('Replay checkpoint SHA differs from a protocol binding')
    iterations = {int(item['checkpoint_iteration']) for item in protocols
                  if 'checkpoint_iteration' in item}
    if len(iterations) > 1:
        raise ValueError('Protocols disagree on the checkpoint iteration')
    iteration = iterations.pop() if iterations else None

    # Merge cases from all protocol files; the gate set below needs the full
    # r14 case list (main + diag + transitions) in one replay run.
    protocol = dict(protocols[0])
    cases = []
    seen = {}
    for source in protocols:
        for case in source['cases']:
            if case['name'] in seen:
                if case != seen[case['name']]:
                    raise ValueError('Conflicting duplicate case: ' + case['name'])
                continue
            merged = dict(case)
            merged.setdefault('_contact_threshold_n', source.get('contact_threshold_n', 5.0))
            merged.setdefault('_touchdown_threshold_n', source.get('touchdown_threshold_n', 40.0))
            merged.setdefault('_liftoff_threshold_n',
                              source.get('liftoff_threshold_n', source.get('contact_threshold_n', 5.0)))
            seen[merged['name']] = merged
            cases.append(merged)
    if not cases:
        raise ValueError('The merged protocol contains no cases')
    protocol['cases'] = cases
    protocol['protocol_paths'] = [str(Path(path).resolve()) for path in options.protocol]
    protocol['protocol_sha256'] = [sha(path) for path in options.protocol]

    import isaacgym  # noqa: F401 -- must precede torch
    import numpy as np
    import torch
    from humanoid.f1_contract import assert_run_admission, verify_checkpoint
    from humanoid.algo.ppo.actor_critic_f1_equivariant import ActorCriticF1Equivariant
    from humanoid.f1_step_events import StepEventStats, StepEventTracker
    from humanoid.f1_ankle_limit import DEFAULT_MAP_DIR, load_ankle_workspace
    # Import the envs package before humanoid.utils: utils/task_registry imports
    # envs.base, and the reverse order triggers a circular import.
    from humanoid.envs import task_registry  # noqa: F401
    from humanoid.utils import get_args

    physical = assert_run_admission('evaluation')
    from humanoid.envs.f1.f1_stage2_ankle_limit_100hz import TASK as STAGE2_TASK
    from humanoid.envs.f1.f1_identified_forward_progress_100hz import (
        identified_configs,
    )
    from humanoid.envs.f1.f1_forward_progress_100hz import F1ForwardProgress100HzEnv
    if options.recipe in ('r14', 'stage1_v2', 'stage1_v3', 'stage1_r14_safe', 'stage1_r14_midlag'):
        task_name = 'f1_walk_stage1'
    else:
        task_name = STAGE2_TASK
    path, metadata = verify_checkpoint(checkpoint_path, required_task=task_name,
                                       required_iteration=iteration)
    if metadata.get('identification_sha256') is None:
        raise ValueError('Replay requires the identified 100 Hz profile')
    if options.recipe == 'lift':
        from humanoid.envs.f1.f1_lowlift_recipe_100hz import (
            F1LowLiftRecipe100HzEnv,
            RECIPE,
            recipe_configs,
        )
        if metadata.get('recipe') != RECIPE:
            raise ValueError('Replay checkpoint is not the low-lift recipe')
        env_base = F1LowLiftRecipe100HzEnv
        group = RECIPE
        cfg, ppo = recipe_configs(physical)
    elif options.recipe == 'r14':
        env_base = F1ForwardProgress100HzEnv
        group = 'r14'
        cfg, ppo = identified_configs(physical)
    elif options.recipe == 'stage1_v2':
        from humanoid.envs.f1.f1_stage1_v2_100hz import (
            F1Stage1V2Env,
            RECIPE as STAGE1_V2_RECIPE,
            stage1_v2_configs,
        )
        if metadata.get('recipe') != STAGE1_V2_RECIPE:
            raise ValueError('Replay checkpoint is not the stage1_v2 recipe')
        env_base = F1Stage1V2Env
        group = STAGE1_V2_RECIPE
        cfg, ppo = stage1_v2_configs(physical)
    elif options.recipe == 'stage1_v3':
        from humanoid.envs.f1.f1_stage1_v3_100hz import (
            F1Stage1V3Env,
            RECIPE as STAGE1_V3_RECIPE,
            stage1_v3_configs,
        )
        if metadata.get('recipe') != STAGE1_V3_RECIPE:
            raise ValueError('Replay checkpoint is not the stage1_v3 recipe')
        env_base = F1Stage1V3Env
        group = STAGE1_V3_RECIPE
        cfg, ppo = stage1_v3_configs(physical)
    elif options.recipe == 'stage1_r14_safe':
        from humanoid.envs.f1.f1_stage1_r14_safe_100hz import (
            F1Stage1R14SafeEnv,
            RECIPE as STAGE1_R14_SAFE_RECIPE,
            stage1_r14_safe_configs,
        )
        if metadata.get('recipe') != STAGE1_R14_SAFE_RECIPE:
            raise ValueError('Replay checkpoint is not the stage1_r14_safe recipe')
        env_base = F1Stage1R14SafeEnv
        group = STAGE1_R14_SAFE_RECIPE
        cfg, ppo = stage1_r14_safe_configs(physical)
    elif options.recipe in ('stage1_r14_midlag', 'stage2_r14_nominal_mild'):
        from humanoid.envs.f1.f1_r14_hedge_100hz import (
            F1Stage1R14MidlagEnv, F1Stage2R14NominalMildEnv, hedge_configs,
        )
        from humanoid.f1_r14_hedge_spec import TRACKS
        track = 'A' if options.recipe == 'stage1_r14_midlag' else 'B'
        group = TRACKS[track]['recipe']
        if metadata.get('recipe') != group:
            raise ValueError('Replay checkpoint does not match the selected r14 hedge recipe')
        env_base = F1Stage1R14MidlagEnv if track == 'A' else F1Stage2R14NominalMildEnv
        cfg, ppo = hedge_configs(physical, track)
    elif options.recipe in ('stage2_from_t218', 'stage2_from_t218_lag25', 's1_midband', 's2_cycle58'):
        if options.recipe in ('s1_midband', 's2_cycle58'):
            import importlib
            mod = importlib.import_module('humanoid.envs.f1.f1_' + options.recipe + '_100hz')
            F1Stage2FromT218Env = mod.F1Stage2FromT218Env
            T218_RECIPE = mod.RECIPE
            stage2_from_t218_configs = mod.stage2_from_t218_configs
        elif options.recipe == 'stage2_from_t218_lag25':
            from humanoid.envs.f1.f1_stage2_from_t218_lag25_100hz import (
                F1Stage2FromT218Lag25Env as F1Stage2FromT218Env, RECIPE as T218_RECIPE,
                stage2_from_t218_lag25_configs as stage2_from_t218_configs,
            )
        else:
            from humanoid.envs.f1.f1_stage2_from_t218_100hz import (
                F1Stage2FromT218Env, RECIPE as T218_RECIPE, stage2_from_t218_configs,
            )
        if metadata.get('recipe') != T218_RECIPE:
            raise ValueError('Replay checkpoint is not the T218 Stage 2 recipe')
        env_base = F1Stage2FromT218Env
        group = T218_RECIPE
        cfg, ppo = stage2_from_t218_configs(physical)
    elif options.recipe == 'stage2_v2':
        from humanoid.envs.f1.f1_stage2_v2_100hz import (
            F1Stage2V2Env,
            RECIPE as STAGE2_V2_RECIPE,
            stage2_v2_configs,
        )
        if metadata.get('recipe') != STAGE2_V2_RECIPE:
            raise ValueError('Replay checkpoint is not the stage2_v2 recipe')
        env_base = F1Stage2V2Env
        group = STAGE2_V2_RECIPE
        cfg, ppo = stage2_v2_configs(physical)
    elif options.recipe == 'stage2_v3':
        from humanoid.envs.f1.f1_stage2_v3_100hz import (
            F1Stage2V3Env,
            RECIPE as STAGE2_V3_RECIPE,
            stage2_v3_configs,
        )
        if metadata.get('recipe') != STAGE2_V3_RECIPE:
            raise ValueError('Replay checkpoint is not the stage2_v3 recipe')
        env_base = F1Stage2V3Env
        group = STAGE2_V3_RECIPE
        cfg, ppo = stage2_v3_configs(physical)
    elif options.recipe == 'stage2_r14':
        from humanoid.envs.f1.f1_stage2_r14_100hz import (
            F1Stage2R14Env,
            STAGE2_R14_RECIPE,
            stage2_r14_configs,
        )
        if metadata.get('recipe') != STAGE2_R14_RECIPE:
            raise ValueError('Replay checkpoint is not the stage2_r14 recipe')
        env_base = F1Stage2R14Env
        group = STAGE2_R14_RECIPE
        cfg, ppo = stage2_r14_configs(physical)
    elif options.recipe == 'r18_ankle_safe':
        from humanoid.envs.f1.f1_stage2_r14_100hz import (
            F1Stage2R14Env,
            R18_SAFE_RECIPE,
            r18_ankle_safe_configs,
        )
        if metadata.get('recipe') != R18_SAFE_RECIPE:
            raise ValueError('Replay checkpoint is not the r18_ankle_safe recipe')
        env_base = F1Stage2R14Env
        group = R18_SAFE_RECIPE
        cfg, ppo = r18_ankle_safe_configs(physical)
    elif options.recipe == 'pitch_floor':
        from humanoid.envs.f1.f1_lowlift_pitch_floor_100hz import (
            F1LowLiftPitchFloor100HzEnv,
            RECIPE as FLOOR_RECIPE,
            pitch_floor_configs,
        )
        if metadata.get('recipe') != FLOOR_RECIPE:
            raise ValueError('Replay checkpoint is not the pitch-floor recipe')
        env_base = F1LowLiftPitchFloor100HzEnv
        group = FLOOR_RECIPE
        cfg, ppo = pitch_floor_configs(physical)
    elif options.recipe == 'lift_scale':
        from humanoid.envs.f1.f1_lowlift_lateral_scale_100hz import (
            F1LowLiftLateralScale100HzEnv,
            RECIPE as SCALE_RECIPE,
            lateral_scale_configs,
        )
        if metadata.get('recipe') != SCALE_RECIPE:
            raise ValueError('Replay checkpoint is not the lateral-scale recipe')
        env_base = F1LowLiftLateralScale100HzEnv
        group = SCALE_RECIPE
        cfg, ppo = lateral_scale_configs(physical)
    else:
        from humanoid.envs.f1.f1_stage2_ankle_limit_100hz import (
            F1Stage2AnkleLimit100HzEnv,
            stage2_configs,
        )
        env_base = F1Stage2AnkleLimit100HzEnv
        group = options.group or metadata.get('stage2_group')
        if group not in ('A', 'B', 'C', 'D') or metadata.get('stage2_group') != group:
            raise ValueError('Stage-2 checkpoint group mismatch with --group/sidecar')
        cfg, ppo = stage2_configs(physical, group)

    torch.manual_seed(protocol.get('seed', 5))
    np.random.seed(protocol.get('seed', 5))
    saved = torch.load(str(path), map_location='cpu')
    if iteration is not None and saved.get('iter') != iteration:
        raise ValueError('Checkpoint tensor update count differs from the protocol')

    output = Path(options.output)
    output.mkdir(parents=True, exist_ok=True)

    class ReplayEnv(env_base):
        active_segment = protocol['cases'][0]['segments'][0]
        command_mode = protocol['cases'][0].get('command_mode', 'twist')
        recording = False
        terminal_event = None

        def _resample_commands(self):
            is_stand = (self.command_mode == 'twist'
                        and all(self.active_segment.get(k, 0.0) == 0 for k in ('vx', 'vy', 'wz')))
            self.explicit_stand_command[:] = is_stand
            self.commands[:, 0] = self.active_segment['vx']
            self.commands[:, 1] = self.active_segment['vy']
            self.commands[:, 3] = self.active_segment.get('heading', 0.0)
            if self.command_mode == 'twist':
                self.commands[:, 2] = self.active_segment['wz']
            if hasattr(self, 'raw_yaw_cmd'):
                self.raw_yaw_cmd[:] = self.commands[:, 2]

        def _reset_dofs(self, env_ids):
            self.dof_pos[env_ids] = self.default_dof_pos
            self.dof_vel[env_ids] = 0
            from isaacgym import gymtorch
            ids = env_ids.to(dtype=torch.int32)
            self.gym.set_dof_state_tensor_indexed(
                self.sim, gymtorch.unwrap_tensor(self.dof_state),
                gymtorch.unwrap_tensor(ids), len(ids))

        def reset_idx(self, env_ids):
            if self.recording and len(env_ids):
                self.terminal_event = {
                    'time_s': float(self.episode_length_buf[0]) * self.dt,
                    'timeout': bool(self.time_out_buf[0]),
                    'base_position': self.root_states[0, :3].detach().cpu().tolist(),
                    'base_rpy_rad': self.base_euler_xyz[0].detach().cpu().tolist()}
                return  # keep the terminal state visible; never hide a fall
            return super().reset_idx(env_ids)

    max_duration = max(sum(s['duration_s'] for s in case['segments'])
                       for case in protocol['cases'])
    cfg.seed = protocol.get('seed', 5)
    cfg.env.execution_mode = 'evaluation'
    cfg.env.num_envs = 1
    cfg.env.enable_headless_render = not options.no_video
    cfg.env.nominal_identification = True
    cfg.env.episode_length_s = max_duration + 1 / protocol['policy_hz']
    cfg.commands.heading_command = ReplayEnv.command_mode == 'heading'
    cfg.commands.yaw_hold = False
    cfg.noise.add_noise = False
    cfg.terrain.mesh_type = 'plane'
    cfg.terrain.curriculum = False
    for key in dir(cfg.domain_rand):
        if key.startswith('randomize_') and isinstance(getattr(cfg.domain_rand, key), bool):
            setattr(cfg.domain_rand, key, False)
    cfg.domain_rand.push_robots = False
    cfg.domain_rand.add_ext_force = False

    from humanoid.envs import task_registry
    task_registry.register(task_name, ReplayEnv, cfg, ppo)
    args = get_args()
    args.task = task_name
    args.num_envs = 1
    args.headless = True
    args.checkpoint_path = str(path)
    env, _ = task_registry.make_env(name=task_name, args=args, env_cfg=cfg)

    # Env construction re-applies the identified profile; restore the replay
    # configuration: Q3 play keeps nominal armature/friction (deterministic
    # nominal values) and the 7 ms ankle LPF, every other randomization off.
    dr = env.cfg.domain_rand
    keep_nominal = {'randomize_coulomb_friction', 'randomize_joint_armature'}
    for key in dir(dr):
        if key.startswith('randomize_') and isinstance(getattr(dr, key), bool):
            if key in keep_nominal:
                continue
            setattr(dr, key, False)
    if options.lag_mode == 'play':
        dr.add_lag = False
        dr.add_dof_lag = False
    else:
        # Training delay distribution: both pure delays on, sampled per episode
        # from the identified ranges (never pinned to the range upper bound).
        dr.add_lag = True
        dr.add_dof_lag = True
        dr.randomize_lag_timesteps = True
        dr.randomize_dof_lag_timesteps = True
        dr.randomize_lag_timesteps_perstep = False
        dr.randomize_dof_lag_timesteps_perstep = False
        # The env was built with the randomization flags off, which typed the delay
        # indices as float; per-episode sampling writes long indices.
        env.lag_timestep = env.lag_timestep.long()
        env.dof_lag_timestep = env.dof_lag_timestep.long()
    dr.randomize_joint_armature_each_joint = True
    if not np.isclose(env.dt, 1 / protocol['policy_hz'], rtol=1e-7, atol=0):
        raise ValueError('Effective replay policy period mismatch: ' + repr(env.dt))

    policy_cfg = {k: getattr(ppo.policy, k) for k in dir(ppo.policy) if not k.startswith('_')}
    policy = ActorCriticF1Equivariant(
        cfg.env.short_frame_stack * cfg.env.num_single_obs, cfg.env.num_single_obs,
        cfg.env.num_privileged_obs, cfg.env.num_actions, **policy_cfg).to(env.device)
    policy.load_state_dict(saved['model_state_dict'], strict=True)
    policy.eval()

    binding = {
        'task': task_name, 'stage2_group': group, 'recipe': options.recipe,
        'lag_mode': options.lag_mode,
        'checkpoint': str(path), 'checkpoint_sha256': sha(path),
        'iteration': int(saved['iter']),
        'protocols': protocol['protocol_paths'],
        'protocol_sha256': protocol['protocol_sha256'], 'seed': protocol.get('seed'),
        'dt': env.dt, 'dof_names': env.dof_names,
        'ankle_limit': metadata.get('ankle_limit'),
        'delivery_tau_s': dr.delivery_tau_d if getattr(dr, 'enable_delivery', False) else None,
        'delays': {'add_lag': bool(dr.add_lag), 'add_dof_lag': bool(dr.add_dof_lag),
                   'action_range': getattr(dr, 'lag_timesteps_range', None),
                   'feedback_range': getattr(dr, 'dof_lag_timesteps_range', None),
                   'per_episode_random': bool(getattr(dr, 'randomize_lag_timesteps', False)
                                              and getattr(dr, 'randomize_dof_lag_timesteps', False))},
        'environment': {'python': sys.version, 'torch': torch.__version__,
                        'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0)},
    }
    (output / 'runtime_binding.json').write_text(
        json.dumps(binding, indent=2) + '\n', encoding='utf-8')

    workspace = load_ankle_workspace(
        DEFAULT_MAP_DIR, device='cpu',
        joint_limit_rad=getattr(cfg.env, 'ankle_limit_joint_limit_rad', None),
        margin_rad=getattr(cfg.env, 'ankle_limit_margin_rad', None),
    )
    names = env.dof_names
    radians_to_degrees = 180 / np.pi
    selected = set(options.case.split(',')) if options.case else None
    summaries = []
    all_rows = []
    try:
        for case in protocol['cases']:
            if selected and case['name'] not in selected:
                continue
            env.recording = False
            env.terminal_event = None
            env.ankle_log = []
            env._ankle_trace_epoch = -1
            env.command_mode = case.get('command_mode', 'twist')
            if env.command_mode not in ('heading', 'twist'):
                raise ValueError('Unsupported replay command mode')
            cfg.commands.heading_command = env.command_mode == 'heading'
            env.active_segment = case['segments'][0]
            obs, _ = env.reset()
            # Training delay distribution: record the actual per-episode sample
            # (never assume the range bound).
            sampled_delays = {
                'action_lag_steps': float(env.lag_timestep[0]) if dr.add_lag else None,
                'feedback_lag_steps': float(env.dof_lag_timestep[0]) if dr.add_dof_lag else None}
            if case.get('gait_start') is not None:
                env.gait_start[0] = float(case['gait_start'])
                env.phase_length_buf[0] = 0
                env.compute_observations()
                obs = env.get_observations()
            env.recording = True
            tracker = StepEventTracker(1, env.device, env.dt)
            step_stats = StepEventStats(1, env.device)
            duration = sum(s['duration_s'] for s in case['segments'])
            windows = segment_windows(case)
            contact_threshold = float(case.get('_contact_threshold_n', 5.0))
            touchdown_threshold = float(case.get('_touchdown_threshold_n', 40.0))
            liftoff_threshold = float(case.get('_liftoff_threshold_n', contact_threshold))
            rows = []
            prev_forces = None
            video = None
            video_frames = 0
            camera = protocol.get('camera', {})
            width = camera.get('width', 720)
            height = camera.get('height', 480)
            stride = camera.get('recording_stride', 10)
            video_path = output / (case['name'] + '.mp4')
            if not options.no_video:
                import cv2
                video = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'),
                                        protocol['policy_hz'] / stride, (width, height))
                if not video.isOpened():
                    raise RuntimeError('Video writer did not open')
            try:
                for step in range(round(duration / env.dt)):
                    elapsed = float(env.episode_length_buf[0]) * env.dt
                    segment = case['segments'][-1]
                    for start, stop, candidate in windows:
                        if elapsed < stop:
                            segment = candidate
                            break
                    if segment is not env.active_segment:
                        env.active_segment = segment
                        env._resample_commands()
                        env.obs_history.pop()
                        env.critic_history.pop()
                        env.compute_observations()
                        obs = env.get_observations()
                    trace = None
                    if step:
                        with torch.no_grad():
                            actions = policy.act_inference(obs.detach())
                        if not torch.isfinite(actions).all():
                            raise ValueError('Non-finite policy output')
                        trace_before = len(env.ankle_log)
                        obs, _, _, _, _ = env.step(actions)
                        if len(env.ankle_log) > trace_before:
                            trace = env.ankle_log[-1]
                    q = env.dof_pos[0].detach().cpu().numpy()
                    qd = (env.default_dof_pos[0] + cfg.control.action_scale
                          * env.actions[0]).detach().cpu().numpy()
                    torques = env.torques[0].detach().cpu().numpy()
                    rpy = env.base_euler_xyz[0].detach().cpu().numpy() * radians_to_degrees
                    forces = env.contact_forces[0, env.feet_indices, 2].detach().cpu().numpy()
                    contact = forces > contact_threshold
                    if prev_forces is None:
                        touchdown = (0, 0)
                        liftoff = (0, 0)
                    else:
                        touchdown = tuple(int(forces[i] >= touchdown_threshold
                                              and prev_forces[i] < touchdown_threshold)
                                          for i in (0, 1))
                        liftoff = tuple(int(forces[i] <= liftoff_threshold
                                            and prev_forces[i] > liftoff_threshold)
                                        for i in (0, 1))
                    prev_forces = forces
                    foot_z = env.rigid_state[0, env.feet_indices, 2].detach().cpu().numpy()
                    foot_x = env.rigid_state[0, env.feet_indices, 0].detach().cpu().numpy()
                    foot_y = env.rigid_state[0, env.feet_indices, 1].detach().cpu().numpy()
                    state = ('double_support' if contact.all() else 'left_support' if contact[0]
                             else 'right_support' if contact[1] else 'flight')
                    row = {
                        'case': case['name'], 'step': step, 'time_s': elapsed,
                        'stage_label': segment.get('label', case['name']),
                        'cmd_x': float(env.commands[0, 0]), 'cmd_y': float(env.commands[0, 1]),
                        'cmd_yaw': float(env.commands[0, 2]), 'raw_cmd_x': segment['vx'],
                        'raw_cmd_y': segment['vy'], 'raw_cmd_yaw': segment.get('wz', 0.0),
                        'phase': float(env._get_phase()[0]),
                        'base_x': float(env.root_states[0, 0]), 'base_y': float(env.root_states[0, 1]),
                        'base_height': float(env.root_states[0, 2]),
                        'base_vel_x': float(env.base_lin_vel[0, 0]),
                        'base_vel_y': float(env.base_lin_vel[0, 1]),
                        'base_vel_yaw': float(env.base_ang_vel[0, 2]),
                        'base_roll': float(rpy[0]), 'base_pitch': float(rpy[1]),
                        'base_yaw': float(rpy[2]), 'foot_fz_l': float(forces[0]),
                        'foot_fz_r': float(forces[1]), 'gait_state': state,
                        'foot_z_l': float(foot_z[0]), 'foot_z_r': float(foot_z[1]),
                        'foot_x_l': float(foot_x[0]), 'foot_y_l': float(foot_y[0]),
                        'foot_x_r': float(foot_x[1]), 'foot_y_r': float(foot_y[1]),
                        'touchdown_l': touchdown[0], 'touchdown_r': touchdown[1],
                        'liftoff_l': liftoff[0], 'liftoff_r': liftoff[1],
                        'terminated': int(env.terminal_event is not None)}
                    for index, name in enumerate(names):
                        row[name + '_des'] = float(qd[index] * radians_to_degrees)
                        row[name + '_act'] = float(q[index] * radians_to_degrees)
                        row[name + '_torque_nm'] = float(torques[index])
                    for column in ANKLE_TRACE_COLUMNS:
                        row.setdefault(column, None)
                    for column in STEP_EVENT_COLUMNS:
                        row.setdefault(column, None)
                    if trace is not None:
                        (row['ankle_raw_left_pitch'], row['ankle_raw_left_roll'],
                         row['ankle_raw_right_pitch'], row['ankle_raw_right_roll'],
                         row['ankle_pd_left_pitch'], row['ankle_pd_left_roll'],
                         row['ankle_pd_right_pitch'], row['ankle_pd_right_roll'],
                         row['ankle_actual_left_pitch'], row['ankle_actual_left_roll'],
                         row['ankle_actual_right_pitch'], row['ankle_actual_right_roll'],
                         row['boundary_limited_left'], row['boundary_limited_right'],
                         row['boundary_actual_left'], row['boundary_actual_right'],
                         row['supports_raw_left'], row['supports_raw_right'],
                         row['supports_pd_left'], row['supports_pd_right']) = trace[1:21]
                    if step:
                        stance = env._get_stance_mask() > 0.5
                        batch = tracker.update(
                            forces[None, :],
                            torch.tensor([[[float(foot_x[0]), float(foot_y[0])],
                                           [float(foot_x[1]), float(foot_y[1])]]],
                                         dtype=torch.float64, device=env.device),
                            torch.tensor([[float(foot_z[0]), float(foot_z[1])]],
                                         dtype=torch.float64, device=env.device),
                            stance)
                        moving = torch.linalg.vector_norm(env.commands[:, :3], dim=1) > (
                            env.cfg.commands.stand_com_threshold)
                        step_stats.update(batch, env.dt, moving)
                        row['step_td_l'] = int(batch.touchdown[0, 0])
                        row['step_td_r'] = int(batch.touchdown[0, 1])
                        row['step_chatter_l'] = int(batch.chatter[0, 0])
                        row['step_chatter_r'] = int(batch.chatter[0, 1])
                        row['step_early_l'] = int(batch.early_touchdown[0, 0])
                        row['step_early_r'] = int(batch.early_touchdown[0, 1])
                        row['step_length_l'] = (float(batch.step_length[0, 0])
                                                if torch.isfinite(batch.step_length[0, 0]) else None)
                        row['step_length_r'] = (float(batch.step_length[0, 1])
                                                if torch.isfinite(batch.step_length[0, 1]) else None)
                        row['swing_peak_l'] = (float(batch.swing_peak[0, 0])
                                               if torch.isfinite(batch.swing_peak[0, 0]) else None)
                        row['swing_peak_r'] = (float(batch.swing_peak[0, 1])
                                               if torch.isfinite(batch.swing_peak[0, 1]) else None)
                    rows.append(row)
                    if not options.no_video and (step % stride == 0 or env.terminal_event):
                        from isaacgym import gymapi
                        import cv2
                        env.gym.fetch_results(env.sim, True)
                        env.gym.step_graphics(env.sim)
                        position = env.root_states[0, :3].detach().cpu().numpy()
                        eye = position + np.array(camera.get('eye_offset_m', [2, -3, 1.5]))
                        target = position + np.array(camera.get('target_offset_m', [0, 0, 0.5]))
                        env.gym.set_camera_location(env.camera_handle, env.envs[0],
                                                    gymapi.Vec3(*eye), gymapi.Vec3(*target))
                        env.gym.render_all_camera_sensors(env.sim)
                        image = env.gym.get_camera_image(env.sim, env.envs[0],
                                                         env.camera_handle, gymapi.IMAGE_COLOR)
                        if image is None or np.size(image) != width * height * 4:
                            raise RuntimeError('GPU camera returned no valid image')
                        frame = cv2.cvtColor(np.asarray(image).reshape(height, width, 4),
                                             cv2.COLOR_RGBA2BGR)
                        label = '%s  %s  t=%.2fs' % (case['name'], row['stage_label'], row['time_s'])
                        cv2.putText(frame, label, (12, 25), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, (255, 255, 255), 2)
                        cv2.putText(frame, 'cmd=(%.2f, %.2f, %.2f)' % (
                            row['cmd_x'], row['cmd_y'], row['cmd_yaw']), (12, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        cv2.putText(frame, 'actual=(%.2f, %.2f, %.2f)' % (
                            row['base_vel_x'], row['base_vel_y'], row['base_vel_yaw']), (12, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        if env.terminal_event:
                            cv2.putText(frame, 'NATIVE TERMINATION - NO RESET', (12, 100),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        video.write(frame)
                        video_frames += 1
                    if env.terminal_event:
                        break
            finally:
                if video is not None:
                    video.release()
            csv_path = output / (case['name'] + '_joints.csv')
            with csv_path.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            all_rows.extend(rows)
            summary = {
                'case': case['name'], 'planned_duration_s': duration,
                'samples': len(rows), 'observed_duration_s': rows[-1]['time_s'],
                'termination': env.terminal_event, 'command_mode': env.command_mode,
                'gait_start': case.get('gait_start'), 'sampled_delays': sampled_delays,
                'touchdowns': {'left': sum(r['touchdown_l'] for r in rows),
                               'right': sum(r['touchdown_r'] for r in rows)},
                'liftoffs': {'left': sum(r['liftoff_l'] for r in rows),
                             'right': sum(r['liftoff_r'] for r in rows)},
                'gait_events': {key: float(value[0])
                                for key, value in step_stats.summary(torch.tensor([0])).items()},
                'foot_height_m': {
                    side: {
                        'max': max(r['foot_z_' + side] for r in rows),
                        'swing_peak': (max(r['foot_z_' + side] for r in rows
                                           if r['foot_fz_' + side] <= liftoff_threshold)
                                       if any(r['foot_fz_' + side] <= liftoff_threshold
                                              for r in rows) else None),
                    }
                    for side in ('l', 'r')},
                'csv': csv_path.name, 'csv_sha256': sha(csv_path),
                'video': None if options.no_video else video_path.name,
                'video_frames': video_frames,
                'video_sha256': None if options.no_video else sha(video_path),
            }
            summaries.append(summary)
            (output / 'replay_cases.json').write_text(
                json.dumps(summaries, indent=2) + '\n', encoding='utf-8')
            print('[replay-case] ' + json.dumps(summary), flush=True)
    finally:
        env.gym.destroy_sim(env.sim)

    metrics = case_metrics(protocol, summaries, all_rows)
    metrics['lag_mode'] = options.lag_mode
    if options.recipe in ('lift', 'lift_scale', 'pitch_floor', 'r14', 'stage1_v2', 'stage1_v3', 'stage1_r14_safe', 'stage1_r14_midlag', 'stage2_r14_nominal_mild', 'stage2_from_t218', 'stage2_from_t218_lag25', 's1_midband', 's2_cycle58', 'stage2_v2', 'stage2_v3', 'stage2_r14', 'r18_ankle_safe'):
        metrics['ankle_actual_map'] = ankle_metrics_from_actual(all_rows, workspace)
        if options.recipe in ('pitch_floor', 'stage1_v2', 'stage1_v3', 'stage1_r14_safe', 'stage1_r14_midlag', 'stage2_r14_nominal_mild', 'stage2_from_t218', 'stage2_from_t218_lag25', 's1_midband', 's2_cycle58', 'stage2_v2', 'stage2_v3', 'stage2_r14', 'r18_ankle_safe'):
            metrics['pitch_floor'] = pitch_floor_metrics(all_rows, workspace)
    else:
        metrics['ankle_workspace'] = ankle_metrics(all_rows, workspace)
    (output / 'metrics.json').write_text(
        json.dumps(metrics, indent=2) + '\n', encoding='utf-8')
    print('[replay] metrics -> ' + str(output / 'metrics.json'), flush=True)


REGISTERED_CASES = ('walk_lateral_turn_stop_25s', 'stand_zero',
                    'cold_left_p0', 'cold_left_p05', 'cold_right_p0', 'cold_right_p05',
                    'forward_then_stop', 'turn_then_stop', 'lateral_then_stop')


def case_metrics(protocol, summaries, rows):
    """The six registered r14 Q3 gates, aggregated over the full case list.

    Gates mirror exp-20261130-001/results.json; the turn->stop gate uses the
    dedicated ``turn_then_stop`` case (not the main protocol's stop segment).
    Any required case missing from this run marks the gate ``incomplete`` instead
    of silently counting a 0/0 pass; a full pass needs all nine cases.
    """
    by_case = {s['case']: s for s in summaries}
    keyed = {}
    for row in rows:
        keyed.setdefault(row['case'], []).append(row)

    def case_rows(name):
        return keyed.get(name, [])

    def label_mean(name, label, field):
        return mean([r[field] for r in case_rows(name) if r['stage_label'] == label])

    def stop_tail(name, seconds=2.0):
        stop_rows = [r for r in case_rows(name) if r['raw_cmd_x'] == 0
                     and r['raw_cmd_y'] == 0 and r['raw_cmd_yaw'] == 0]
        if not stop_rows:
            return float('nan')
        end = stop_rows[-1]['time_s']
        return mean([abs(r['base_vel_x']) for r in stop_rows
                     if r['time_s'] >= end - seconds])

    def gate(name, result, value):
        return {'gate': name, 'value': value, 'result': result}

    def numeric_gate(name, value, check):
        if value is None or not isinstance(value, float) or value != value:
            return gate(name, 'incomplete', value)
        return gate(name, 'pass' if check(value) else 'fail', value)

    missing_all = [name for name in REGISTERED_CASES if name not in by_case]
    terminated = [s['case'] for s in summaries if s['termination'] is not None]
    if missing_all:
        completion = gate('9 cases complete with no native termination',
                          'incomplete', 'missing: ' + ', '.join(missing_all))
    elif terminated:
        completion = gate('9 cases complete with no native termination', 'fail',
                          'terminated: ' + ', '.join(terminated))
    else:
        completion = gate('9 cases complete with no native termination', 'pass', '9/9')
    gates = [completion]

    main = 'walk_lateral_turn_stop_25s'
    forward_vx = label_mean(main, 'Forward', 'base_vel_x') if main in by_case else None
    lateral_vy = label_mean(main, 'Strafe left', 'base_vel_y') if main in by_case else None
    gates.append(numeric_gate('guard forward mean vx >= 0.22 m/s', forward_vx,
                              lambda value: value >= 0.22))
    gates.append(numeric_gate('25 s lateral mean body vy >= 0.24 m/s', lateral_vy,
                              lambda value: value >= 0.24))

    cold = []
    for label, names in (('cold_left', ('cold_left_p0', 'cold_left_p05')),
                         ('cold_right', ('cold_right_p0', 'cold_right_p05'))):
        values = {}
        for name in names:
            if name not in by_case:
                continue
            along = mean([(1 if r['raw_cmd_y'] > 0 else -1) * r['base_vel_y']
                          for r in case_rows(name)])
            drift = mean([r['base_vel_x'] for r in case_rows(name)])
            cold.append({'case': name, 'along_vy': along, 'vx_drift': drift})
            values[name] = along
        if any(name not in by_case for name in names):
            result, value = 'incomplete', 'missing: ' + ', '.join(
                name for name in names if name not in by_case)
        else:
            value = ' / '.join('%.4f' % values[name] for name in names)
            result = 'pass' if all(values[name] >= 0.24 for name in names) else 'fail'
        label_text = ('cold_left p0/p05 mean body vy >= 0.24' if label == 'cold_left'
                      else 'cold_right p0/p05 along-command vy >= 0.24')
        gates.append(gate(label_text, result, value))

    turn_stop = stop_tail('turn_then_stop') if 'turn_then_stop' in by_case else None
    gates.append(numeric_gate('guard turn->stop mean|vx| <= 0.05', turn_stop,
                              lambda value: abs(value) <= 0.05))

    transitions = {}
    for name in ('forward_then_stop', 'turn_then_stop', 'lateral_then_stop'):
        if name in by_case:
            transitions[name] = {'stop_abs_vx': stop_tail(name)}
    stand = {}
    if 'stand_zero' in by_case:
        stand = {'mean_abs_vx': mean([abs(r['base_vel_x']) for r in case_rows('stand_zero')]),
                 'mean_abs_vy': mean([abs(r['base_vel_y']) for r in case_rows('stand_zero')]),
                 'mean_abs_wz': mean([abs(r['base_vel_yaw']) for r in case_rows('stand_zero')])}

    results = [item['result'] for item in gates]
    verdict = ('pass' if all(result == 'pass' for result in results)
               else 'incomplete' if 'incomplete' in results else 'fail')
    metrics_extra = {'main_turn_mean_wz': label_mean(main, 'Turn left', 'base_vel_yaw')
                     if main in by_case else None,
                     'stand_zero': stand}
    return {'gates': gates, 'verdict': verdict, 'cold': cold,
            'transitions': transitions, 'cases': summaries, **metrics_extra}


ANKLE_ACT_JOINTS = ('left_ankle_pitch_joint', 'left_ankle_roll_joint',
                    'right_ankle_pitch_joint', 'right_ankle_roll_joint')


def ankle_metrics_from_actual(rows, workspace):
    """Recipe replay: actual ankle angles vs the deployment parallel-map workspace.

    Training runs without the ankle limiter, so the acceptance item is measured
    on the measured joint angles: frames outside the map, true-boundary margin,
    and the per-phase split; the forward (vx=0.4) segment is reported separately.
    """
    import math
    import torch
    traced = [row for row in rows if row.get(ANKLE_ACT_JOINTS[0] + '_act') is not None]
    if not traced:
        return {'samples': 0}
    radians = math.pi / 180.0

    forward = [row for row in traced
               if round(float(row['raw_cmd_x']), 2) == 0.4
               and round(float(row['raw_cmd_y']), 2) == 0.0
               and round(float(row['raw_cmd_yaw']), 2) == 0.0]

    def block(side, subset):
        if not subset:
            return {'frames': 0}
        pitch = ANKLE_ACT_JOINTS[0 if side == 'left' else 2] + '_act'
        roll = ANKLE_ACT_JOINTS[1 if side == 'left' else 3] + '_act'
        q = torch.tensor([[float(row[pitch]) * radians, float(row[roll]) * radians]
                          for row in subset], dtype=torch.float64)
        supported = workspace.supports(q, side)
        boundary = workspace.boundary_radius(q, side)
        margin = boundary - torch.hypot(q[:, 0], q[:, 1])
        phases = []
        for row in subset:
            s = math.sin(2 * math.pi * float(row['phase']))
            phases.append('stance' if (side == 'left' and s >= 0) or (side == 'right' and s < 0)
                          else 'swing')
        stance = torch.tensor([p == 'stance' for p in phases])
        swing = ~stance
        out = {'frames': len(subset),
               'out_of_bound_frames': int((~supported).sum()),
               'out_of_bound_rate': float((~supported).to(torch.float64).mean()),
               'margin_min_rad': float(margin.min()),
               'margin_mean_rad': float(margin.mean()),
               'stance_frames': int(stance.sum()),
               'stance_out_of_bound': int((~supported & stance).sum()),
               'swing_frames': int(swing.sum()),
               'swing_out_of_bound': int((~supported & swing).sum())}
        return out

    result = {'samples': len(traced),
              'definition': 'measured ankle joint angles vs deployment parallel-map workspace '
                            '(supports() and true boundary along the ray)'}
    for side in ('left', 'right'):
        result[side] = block(side, traced)
        result[side + '_forward_vx04'] = block(side, forward)
    return result


def pitch_floor_metrics(rows, workspace):
    """r20 A: measured ankle pitch floor statistics on the pure-forward segment."""
    import math
    import torch
    traced = [row for row in rows if row.get(ANKLE_ACT_JOINTS[0] + '_act') is not None]
    if not traced:
        return {'samples': 0}
    radians = math.pi / 180.0
    forward = [row for row in traced
               if round(float(row['raw_cmd_x']), 2) == 0.4
               and round(float(row['raw_cmd_y']), 2) == 0.0
               and round(float(row['raw_cmd_yaw']), 2) == 0.0]
    result = {'samples': len(traced), 'forward_frames': len(forward),
              'definition': 'measured ankle pitch vs -0.40 rad floor and the true '
                            'parallel-map boundary, pure-forward vx=0.4 segment'}
    for side in ('left', 'right'):
        pitch_col = (ANKLE_ACT_JOINTS[0] if side == 'left' else ANKLE_ACT_JOINTS[2]) + '_act'
        roll_col = (ANKLE_ACT_JOINTS[1] if side == 'left' else ANKLE_ACT_JOINTS[3]) + '_act'
        pitch = torch.tensor([float(row[pitch_col]) * radians for row in forward],
                             dtype=torch.float64)
        q = torch.tensor([[float(row[pitch_col]) * radians, float(row[roll_col]) * radians]
                          for row in forward], dtype=torch.float64)
        phases = []
        for row in forward:
            s = math.sin(2 * math.pi * float(row['phase']))
            phases.append('stance' if (side == 'left' and s >= 0) or
                          (side == 'right' and s < 0) else 'swing')
        stance = torch.tensor([p == 'stance' for p in phases])
        supported = workspace.supports(q, side)
        margin = workspace.boundary_radius(q, side) - torch.hypot(q[:, 0], q[:, 1])
        below = pitch < -0.40
        excess = (-0.40 - pitch).clamp_min(0.0)
        result[side] = {
            'frames': len(forward),
            'min_pitch_rad': float(pitch.min()) if len(pitch) else None,
            'frames_below_floor': int(below.sum()),
            'share_below_floor': float(below.to(torch.float64).mean()) if len(pitch) else None,
            'max_excess_rad': float(excess.max()) if len(excess) else None,
            'stance_below': int((below & stance).sum()),
            'swing_below': int((below & ~stance).sum()),
            'map_out_of_bound_frames': int((~supported).sum()),
            'map_margin_min_rad': float(margin.min()) if len(margin) else None,
            'map_margin_mean_rad': float(margin.mean()) if len(margin) else None,
        }
    return result


def ankle_metrics(rows, workspace):
    """PD-target compliance / projection / feedback margin from the ankle trace.

    Support and boundary decisions are recomputed in CPU float64 with the same
    workspace module the training environment uses; the logged GPU flags are
    cross-checked and any disagreement is reported (should stay zero).
    """
    import torch
    traced = [r for r in rows if r.get('ankle_pd_left_pitch') is not None]
    if not traced:
        return {'samples': 0}

    def tensor(side, field):
        return torch.tensor(
            [[r['ankle_%s_%s_pitch' % (field, side)], r['ankle_%s_%s_roll' % (field, side)]]
             for r in traced], dtype=torch.float64)

    result = {'samples': len(traced), 'projection_tolerance_rad': PROJECTION_TOL,
              'margin_definition': 'true workspace boundary along the ray from neutral '
                                   '(independent of the configured limiter margin)'}
    for side in ('left', 'right'):
        raw = tensor(side, 'raw')
        pd = tensor(side, 'pd')
        actual = tensor(side, 'actual')
        projection = torch.hypot(raw[:, 0] - pd[:, 0], raw[:, 1] - pd[:, 1])
        projected = projection > PROJECTION_TOL
        supports_raw = workspace.supports(raw, side)
        supports_pd = workspace.supports(pd, side)
        # True workspace boundary along each ray (independent of the 0.07 rad
        # limiter margin), so interior margins are not clipped at the margin.
        pd_boundary = workspace.boundary_radius(pd, side)
        actual_boundary = workspace.boundary_radius(actual, side)
        pd_margin = pd_boundary - torch.hypot(pd[:, 0], pd[:, 1])
        actual_margin = actual_boundary - torch.hypot(actual[:, 0], actual[:, 1])
        logged_support_mismatch = sum(
            1 for row, flag in zip(traced, supports_pd.tolist())
            if bool(row['supports_pd_%s' % side]) != bool(flag))
        margin_projected = projected & supports_raw
        result[side] = {
            'pd_target_compliance_rate': float(supports_pd.to(torch.float64).mean()),
            'raw_target_supported_rate': float(supports_raw.to(torch.float64).mean()),
            'margin_projected_rate': float(margin_projected.to(torch.float64).mean()),
            'projection_rate': float(projected.to(torch.float64).mean()),
            'projection_mean_rad': float(projection.mean()),
            'projection_max_rad': float(projection.max()),
            'pd_margin_mean_rad': float(pd_margin.mean()),
            'pd_margin_min_rad': float(pd_margin.min()),
            'feedback_margin_mean_rad': float(actual_margin.mean()),
            'feedback_margin_min_rad': float(actual_margin.min()),
            'logged_support_flag_mismatches': int(logged_support_mismatch),
        }
    return result


if __name__ == '__main__':
    main()
