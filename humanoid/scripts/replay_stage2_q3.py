"""Q3 acceptance replay for a stage-2 (A/B) checkpoint; never learns.

Same protocol files as the r14 Q3 acceptance (r14's main-protocol, diag-4case and
transitions JSONs with the A/B checkpoint fields updated):

  * --lag-mode play (default): both pure delays OFF, identified dynamics and the
    7 ms ankle torque low-pass kept (exactly the r14 Q3 play configuration).
  * --lag-mode train: replay under the training delay distribution (action
    5-40 ms, joint feedback 0-40 ms), reported as a separate output.

Artifacts per case: <case>_joints.csv (100 Hz feedback plus the ankle target
trace: raw target, limited PD target, measured joint angle, map boundary radius
and support flags), <case>.mp4 (unless --no-video) and replay_cases.json.
metrics.json carries the registered Q3 gates and the ankle workspace block:
PD-target compliance rate, raw-target support rate, margin-triggered projection
rate, projection magnitude and feedback margin per side.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

PROJECTION_TOL = 1e-12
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
    parser.add_argument('--protocol', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--group', default=None, choices=('A', 'B'),
                        help='defaults to the checkpoint sidecar stage2_group')
    parser.add_argument('--lag-mode', default='play', choices=('play', 'train'))
    parser.add_argument('--case', default=None, help='comma-separated subset')
    parser.add_argument('--no-video', action='store_true')
    options, native_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + native_args

    training_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(training_root))
    protocol = json.loads(Path(options.protocol).read_text(encoding='utf-8'))
    if protocol.get('policy_hz') != 100:
        raise ValueError('Q3 protocols are bound to the 100 Hz policy period')
    if protocol.get('policy_class', 'ActorCriticF1Equivariant') != 'ActorCriticF1Equivariant':
        raise ValueError('Q3 protocols require the mirror-equivariant actor')
    checkpoint_path = Path(options.checkpoint).resolve(strict=True)
    if sha(checkpoint_path) != protocol.get('checkpoint_sha256'):
        raise ValueError('Replay checkpoint SHA differs from the protocol binding')
    if 'checkpoint_iteration' in protocol:
        iteration = int(protocol['checkpoint_iteration'])
    else:
        iteration = None

    import isaacgym  # noqa: F401 -- must precede torch
    import numpy as np
    import torch
    from humanoid.f1_contract import assert_run_admission, verify_checkpoint
    from humanoid.envs.f1.f1_stage2_ankle_limit_100hz import (
        F1Stage2AnkleLimit100HzEnv,
        stage2_configs,
        TASK,
    )
    from humanoid.algo.ppo.actor_critic_f1_equivariant import ActorCriticF1Equivariant
    from humanoid.f1_ankle_limit import DEFAULT_MAP_DIR, load_ankle_workspace
    from humanoid.utils import get_args

    physical = assert_run_admission('evaluation')
    path, metadata = verify_checkpoint(checkpoint_path, required_task=TASK,
                                       required_iteration=iteration)
    group = options.group or metadata.get('stage2_group')
    if group not in ('A', 'B') or metadata.get('stage2_group') != group:
        raise ValueError('Stage-2 checkpoint group mismatch with --group/sidecar')
    if metadata.get('identification_sha256') is None:
        raise ValueError('Stage-2 replay requires the identified 100 Hz profile')

    torch.manual_seed(protocol.get('seed', 5))
    np.random.seed(protocol.get('seed', 5))
    saved = torch.load(str(path), map_location='cpu')
    if iteration is not None and saved.get('iter') != iteration:
        raise ValueError('Checkpoint tensor update count differs from the protocol')

    output = Path(options.output)
    output.mkdir(parents=True, exist_ok=True)
    cfg, ppo = stage2_configs(physical, group)

    class ReplayEnv(F1Stage2AnkleLimit100HzEnv):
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
    cfg.noise.add_noise = False
    cfg.terrain.mesh_type = 'plane'
    cfg.terrain.curriculum = False
    for key in dir(cfg.domain_rand):
        if key.startswith('randomize_') and isinstance(getattr(cfg.domain_rand, key), bool):
            setattr(cfg.domain_rand, key, False)
    cfg.domain_rand.push_robots = False
    cfg.domain_rand.add_ext_force = False

    from humanoid.envs import task_registry
    task_registry.register(TASK, ReplayEnv, cfg, ppo)
    args = get_args()
    args.task = TASK
    args.num_envs = 1
    args.headless = True
    args.checkpoint_path = str(path)
    env, _ = task_registry.make_env(name=TASK, args=args, env_cfg=cfg)

    # Env construction re-applies the identified profile; restore the replay
    # configuration: Q3 play keeps nominal armature/friction (deterministic
    # nominal values) and the 7 ms ankle LPF, every other randomization off.
    dr = env.cfg.domain_rand
    keep_nominal = {'randomize_coulomb_friction', 'randomize_joint_armature'}
    if options.lag_mode == 'play':
        dr.add_lag = False
        dr.add_dof_lag = False
    for key in dir(dr):
        if key.startswith('randomize_') and isinstance(getattr(dr, key), bool):
            if key in keep_nominal:
                continue
            if options.lag_mode == 'train' and (key.startswith('randomize_lag')
                                                or key.startswith('randomize_dof_lag')):
                continue
            setattr(dr, key, False)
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
        'task': TASK, 'stage2_group': group, 'lag_mode': options.lag_mode,
        'checkpoint': str(path), 'checkpoint_sha256': sha(path),
        'iteration': int(saved['iter']), 'protocol': str(Path(options.protocol).resolve()),
        'protocol_sha256': sha(options.protocol), 'seed': protocol.get('seed'),
        'dt': env.dt, 'dof_names': env.dof_names,
        'ankle_limit': metadata.get('ankle_limit'),
        'delivery_tau_s': dr.delivery_tau_d if getattr(dr, 'enable_delivery', False) else None,
        'delays': {'add_lag': bool(dr.add_lag), 'add_dof_lag': bool(dr.add_dof_lag),
                   'action_range': getattr(dr, 'lag_timesteps_range', None),
                   'feedback_range': getattr(dr, 'dof_lag_timesteps_range', None)},
        'environment': {'python': sys.version, 'torch': torch.__version__,
                        'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0)},
    }
    (output / 'runtime_binding.json').write_text(
        json.dumps(binding, indent=2) + '\n', encoding='utf-8')

    workspace = load_ankle_workspace(DEFAULT_MAP_DIR, device='cpu')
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
            if case.get('gait_start') is not None:
                env.gait_start[0] = float(case['gait_start'])
                env.phase_length_buf[0] = 0
                env.compute_observations()
                obs = env.get_observations()
            env.recording = True
            duration = sum(s['duration_s'] for s in case['segments'])
            windows = segment_windows(case)
            rows = []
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
                    contact = forces > protocol.get('contact_threshold_n', 5.0)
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
                        'terminated': int(env.terminal_event is not None)}
                    for index, name in enumerate(names):
                        row[name + '_des'] = float(qd[index] * radians_to_degrees)
                        row[name + '_act'] = float(q[index] * radians_to_degrees)
                        row[name + '_torque_nm'] = float(torques[index])
                    for column in ANKLE_TRACE_COLUMNS:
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
                'gait_start': case.get('gait_start'),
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
    metrics['ankle_workspace'] = ankle_metrics(all_rows, workspace)
    (output / 'metrics.json').write_text(
        json.dumps(metrics, indent=2) + '\n', encoding='utf-8')
    print('[replay] metrics -> ' + str(output / 'metrics.json'), flush=True)


def case_metrics(protocol, summaries, rows):
    """Registered r14 Q3 gates, evaluated identically for the A/B checkpoints."""
    gates = [{'gate': 'all cases complete with no native termination',
              'value': '%d/%d' % (sum(1 for s in summaries if s['termination'] is None),
                                  len(summaries)),
              'result': 'pass' if all(s['termination'] is None for s in summaries) else 'fail'}]
    by_case = {s['case']: s for s in summaries}
    keyed = {}
    for row in rows:
        keyed.setdefault(row['case'], []).append(row)

    def case_rows(name):
        return keyed.get(name, [])

    def label_mean(name, label, field):
        values = [r[field] for r in case_rows(name) if r['stage_label'] == label]
        return mean(values)

    def stop_tail(name, seconds=2.0):
        rows_case = case_rows(name)
        stop_rows = [r for r in rows_case if r['raw_cmd_x'] == 0 and r['raw_cmd_y'] == 0
                     and r['raw_cmd_yaw'] == 0]
        if not stop_rows:
            return float('nan')
        end = stop_rows[-1]['time_s']
        values = [abs(r['base_vel_x']) for r in stop_rows if r['time_s'] >= end - seconds]
        return mean(values)

    main = 'walk_lateral_turn_stop_25s'
    if main in by_case:
        forward_vx = label_mean(main, 'Forward', 'base_vel_x')
        lateral_vy = label_mean(main, 'Strafe left', 'base_vel_y')
        turn_wz = label_mean(main, 'Turn left', 'base_vel_yaw')
        stop_abs = stop_tail(main)
        gates.extend([
            {'gate': 'forward mean vx >= 0.22 m/s', 'value': forward_vx,
             'result': 'pass' if forward_vx >= 0.22 else 'fail'},
            {'gate': 'lateral mean vy >= 0.24 m/s', 'value': lateral_vy,
             'result': 'pass' if lateral_vy >= 0.24 else 'fail'},
            {'gate': 'turn->stop mean |vx| <= 0.05 m/s', 'value': stop_abs,
             'result': 'pass' if abs(stop_abs) <= 0.05 else 'fail'},
        ])
        metrics_extra = {'main_turn_mean_wz': turn_wz}
    else:
        metrics_extra = {}

    cold = []
    for name in ('cold_left_p0', 'cold_left_p05', 'cold_right_p0', 'cold_right_p05'):
        if name not in by_case:
            continue
        rows_case = case_rows(name)
        along = mean([(1 if r['raw_cmd_y'] > 0 else -1) * r['base_vel_y'] for r in rows_case])
        drift = mean([r['base_vel_x'] for r in rows_case])
        cold.append({'case': name, 'along_vy': along, 'vx_drift': drift})
        gates.append({'gate': '%s along-command vy >= 0.24 m/s' % name,
                      'value': along, 'result': 'pass' if along >= 0.24 else 'fail'})

    transitions = {}
    for name in ('forward_then_stop', 'turn_then_stop', 'lateral_then_stop'):
        if name not in by_case:
            continue
        stop_abs = stop_tail(name)
        transitions[name] = {'stop_abs_vx': stop_abs}
        gates.append({'gate': '%s stop mean |vx| <= 0.05 m/s' % name,
                      'value': stop_abs,
                      'result': 'pass' if abs(stop_abs) <= 0.05 else 'fail'})

    return {'gates': gates, 'cold': cold,
            'transitions': transitions, 'cases': summaries, **metrics_extra}


def ankle_metrics(rows, workspace):
    """PD-target compliance / projection / feedback margin from the ankle trace.

    Support and boundary decisions are recomputed in CPU float64 with the same
    workspace module the training environment uses; the logged GPU flags are
    cross-checked and any disagreement is reported (should stay zero).
    """
    import numpy as np
    import torch
    traced = [r for r in rows if r.get('ankle_pd_left_pitch') is not None]
    if not traced:
        return {'samples': 0}

    def tensor(side, field):
        return torch.tensor(
            [[r['ankle_%s_%s_pitch' % (field, side)], r['ankle_%s_%s_roll' % (field, side)]]
             for r in traced], dtype=torch.float64)

    result = {'samples': len(traced), 'projection_tolerance_rad': PROJECTION_TOL}
    for side in ('left', 'right'):
        raw = tensor(side, 'raw')
        pd = tensor(side, 'pd')
        actual = tensor(side, 'actual')
        projection = torch.hypot(raw[:, 0] - pd[:, 0], raw[:, 1] - pd[:, 1])
        projected = projection > PROJECTION_TOL
        supports_raw = workspace.supports(raw, side)
        supports_pd = workspace.supports(pd, side)
        _, pd_info = workspace.limit_with_info(pd, side)
        _, actual_info = workspace.limit_with_info(actual, side)
        pd_margin = pd_info['boundary_radius'] - torch.hypot(pd[:, 0], pd[:, 1])
        actual_margin = actual_info['boundary_radius'] - torch.hypot(actual[:, 0], actual[:, 1])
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