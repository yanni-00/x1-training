"""Shared gait step-event definition for F1 training and replay.

Owner rule (2026-12-05): one step = one foot completes liftoff -> next touchdown.
Raw contact-threshold crossings are debounced so a landing bounce is not counted
as an extra step:

  * liftoff requires the foot to have been in stance for >= min_stance_s and the
    force to fall below ``off_n``;
  * touchdown requires the force to rise to ``on_n`` after an air phase of
    >= min_air_s; shorter air phases are rejected and reported as chatter;
  * a touchdown while the reference gait schedule says the foot should still be
    in swing is reported as an early touchdown.

Training (reward/statistics) and Q3 replay both call this tracker, so cadence,
step length and swing peak use the same definition on both sides.
"""
from collections import namedtuple

import torch

StepBatch = namedtuple('StepBatch', ['touchdown', 'liftoff', 'chatter', 'early_touchdown',
                                     'step_length', 'swing_peak', 'air_time'])


class StepEventTracker:
    def __init__(self, num_envs, device, dt, on_n=40.0, off_n=5.0,
                 min_air_s=0.05, min_stance_s=0.05):
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.dt = float(dt)
        self.on_n = float(on_n)
        self.off_n = float(off_n)
        self.min_air_steps = max(1, int(round(min_air_s / self.dt)))
        self.min_stance_steps = max(1, int(round(min_stance_s / self.dt)))
        self.in_air = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
        self.stance_steps = torch.zeros(self.num_envs, 2, dtype=torch.long, device=self.device)
        self.air_steps = torch.zeros(self.num_envs, 2, dtype=torch.long, device=self.device)
        self.base_z = torch.zeros(self.num_envs, 2, dtype=torch.float64, device=self.device)
        self.peak = torch.zeros(self.num_envs, 2, dtype=torch.float64, device=self.device)
        self.last_touchdown_pos = torch.full((self.num_envs, 2, 2), float('nan'),
                                             dtype=torch.float64, device=self.device)
        self.last_touchdown_time = torch.full((self.num_envs, 2), float('nan'),
                                              dtype=torch.float64, device=self.device)
        self.time = torch.zeros(self.num_envs, dtype=torch.float64, device=self.device)

    def reset(self, env_ids):
        if len(env_ids) == 0:
            return
        self.in_air[env_ids] = False
        self.stance_steps[env_ids] = 0
        self.air_steps[env_ids] = 0
        self.base_z[env_ids] = 0.0
        self.peak[env_ids] = 0.0
        self.last_touchdown_pos[env_ids] = float('nan')
        self.last_touchdown_time[env_ids] = float('nan')
        self.time[env_ids] = 0.0

    def update(self, foot_force, foot_xy, foot_z, stance_reference):
        """One policy step for all envs.

        foot_force (N,2) contact normal force, foot_xy (N,2,2), foot_z (N,2) world z,
        stance_reference (N,2) bool: True where the gait schedule says stance.
        Returns per-env events for this step.
        """
        self.time += self.dt
        force = foot_force.to(torch.float64)
        pos = foot_xy.to(torch.float64)
        z = foot_z.to(torch.float64)
        stance = stance_reference.bool()

        touchdown = torch.zeros_like(self.in_air)
        liftoff = torch.zeros_like(self.in_air)
        chatter = torch.zeros_like(self.in_air)
        early = torch.zeros_like(self.in_air)
        air_time = torch.zeros(self.num_envs, 2, dtype=torch.float64, device=self.device)
        step_length = torch.full((self.num_envs, 2), float('nan'),
                                 dtype=torch.float64, device=self.device)
        swing_peak = torch.full((self.num_envs, 2), float('nan'),
                                dtype=torch.float64, device=self.device)

        # Liftoff: stance long enough and force below the release threshold.
        take_off = (~self.in_air) & (force < self.off_n) & \
                   (self.stance_steps >= self.min_stance_steps)
        if take_off.any():
            self.base_z[take_off] = z[take_off]
            self.peak[take_off] = 0.0
            self.air_steps[take_off] = 0
            liftoff |= take_off
        self.in_air |= take_off
        self.stance_steps = torch.where(self.in_air, torch.zeros_like(self.stance_steps),
                                        self.stance_steps + 1)

        # Air phase: accumulate peak relative height.
        in_air_now = self.in_air
        self.air_steps = torch.where(in_air_now, self.air_steps + 1, self.air_steps)
        lift = z - self.base_z
        self.peak = torch.where(in_air_now, torch.maximum(self.peak, lift), self.peak)

        # Touchdown: force reaches the contact threshold while in air.
        land = in_air_now & (force >= self.on_n)
        if land.any():
            valid = self.air_steps >= self.min_air_steps
            chatter |= land & ~valid
            touchdown |= land & valid
            air_time = torch.where(land & valid, self.air_steps.to(torch.float64) * self.dt,
                                   air_time)
            swing_peak = torch.where(land & valid, self.peak, swing_peak)
            early |= land & valid & (~stance)
            previous = self.last_touchdown_pos
            move = torch.linalg.vector_norm(pos - previous, dim=-1)
            step_length = torch.where(land & valid & torch.isfinite(previous).all(dim=-1),
                                      move, step_length)
            self.last_touchdown_pos = torch.where(land.unsqueeze(-1), pos,
                                                  self.last_touchdown_pos)
            self.last_touchdown_time = torch.where(land, self.time.unsqueeze(-1),
                                                   self.last_touchdown_time)
            self.in_air &= ~land
            self.stance_steps = torch.where(land, torch.zeros_like(self.stance_steps),
                                            self.stance_steps)
        # Stance bookkeeping for feet that stayed on the ground.
        still_stance = ~self.in_air
        self.stance_steps = torch.where(still_stance & ~land,
                                        self.stance_steps + 1, self.stance_steps)
        return StepBatch(touchdown, liftoff, chatter, early, step_length, swing_peak, air_time)


class StepEventStats:
    """Running per-env accumulator for episode logging."""

    def __init__(self, num_envs, device):
        self.device = torch.device(device)
        zeros = torch.zeros(num_envs, dtype=torch.float64, device=self.device)
        self.steps = zeros.clone()
        self.chatter = zeros.clone()
        self.early = zeros.clone()
        self.step_length_sum = zeros.clone()
        self.step_length_count = zeros.clone()
        self.swing_peak_sum = zeros.clone()
        self.swing_peak_count = zeros.clone()
        self.episode_time = zeros.clone()

    def update(self, batch, dt):
        valid = batch.touchdown
        self.steps += valid.to(torch.float64).sum(dim=1)
        self.chatter += batch.chatter.to(torch.float64).sum(dim=1)
        self.early += batch.early_touchdown.to(torch.float64).sum(dim=1)
        finite = torch.isfinite(batch.step_length)
        self.step_length_sum += torch.where(finite, batch.step_length, torch.zeros_like(batch.step_length)).sum(dim=1)
        self.step_length_count += finite.to(torch.float64).sum(dim=1)
        peak_ok = torch.isfinite(batch.swing_peak)
        self.swing_peak_sum += torch.where(peak_ok, batch.swing_peak, torch.zeros_like(batch.swing_peak)).sum(dim=1)
        self.swing_peak_count += peak_ok.to(torch.float64).sum(dim=1)
        self.episode_time += dt

    def summary(self, env_ids):
        steps = self.steps[env_ids]
        time = self.episode_time[env_ids].clamp(min=1e-6)
        lengths = self.step_length_sum[env_ids] / self.step_length_count[env_ids].clamp(min=1.0)
        peaks = self.swing_peak_sum[env_ids] / self.swing_peak_count[env_ids].clamp(min=1.0)
        return {
            'step_event_cadence_hz': (steps / time).to(torch.float),
            'step_event_chatter_per_s': (self.chatter[env_ids] / time).to(torch.float),
            'step_event_early_td_per_s': (self.early[env_ids] / time).to(torch.float),
            'step_event_step_length_m': lengths.to(torch.float),
            'step_event_swing_peak_m': peaks.to(torch.float),
        }

    def reset(self, env_ids):
        for name in ('steps', 'chatter', 'early', 'step_length_sum', 'step_length_count',
                     'swing_peak_sum', 'swing_peak_count', 'episode_time'):
            getattr(self, name)[env_ids] = 0.0