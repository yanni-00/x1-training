"""r29: r28 recipe (r27 continuous-decay forward bonus + pure-straight rearward-pitch cost
applied AFTER the episode reward zero-clip) with the ONLY change being the cost scale
0.5 -> 5.0 (intensity arm; r28 was the 0.5 intensity control at the same parent and updates).

Per-step cost = scale * dt * max(-pitch_deg - 9, 0) / 9. At scale 5.0 on the r28 straight
replay (mean -13.73 deg) this is ~0.05253/step, ~10x r28; record the actual cost from training.
"""
import math

import torch

from .f1_forward_pitch_decay_50hz import (
    F1ForwardPitchDecay50HzCfg, F1ForwardPitchDecay50HzEnv)


class F1ForwardPitchPenalty50HzCfg(F1ForwardPitchDecay50HzCfg):
    class env(F1ForwardPitchDecay50HzCfg.env):
        reward_semantics = (
            'stage1_sagittal_and_lateral_target_with_late_swing_direction_'
            'and_forward_pitch_decay_and_straight_rearward_cost_scale5_v2')

    class rewards(F1ForwardPitchDecay50HzCfg.rewards):
        # Pure-straight rearward pitch cost: 0 at <= band, grows linearly past it,
        # independent of speed. Subtracted from the (already zero-clipped) reward in step().
        rearward_pitch_band_deg = 9.0
        rearward_pitch_cost_scale = 5.0


class F1ForwardPitchPenalty50HzEnv(F1ForwardPitchDecay50HzEnv):
    def _rearward_pitch_cost(self):
        cfg = self.cfg.rewards
        threshold = self.cfg.commands.stand_com_threshold
        pure = ((self.commands[:, 0] > threshold)
                & (self.commands[:, 1].abs() <= threshold)
                & (self.commands[:, 2].abs() <= threshold))
        lean_deg = (-self.base_euler_xyz[:, 1]) * (180.0 / math.pi)
        excess = torch.clamp(lean_deg - cfg.rearward_pitch_band_deg, min=0.0)
        cost = cfg.rearward_pitch_cost_scale * self.dt * (excess / cfg.rearward_pitch_band_deg)
        return torch.where(pure, cost, torch.zeros_like(cost))

    def step(self, actions):
        obs, privileged, rewards, dones, infos = super().step(actions)
        cost = self._rearward_pitch_cost()
        # Apply AFTER the base reward zero-clip so the cost truly reaches the policy.
        rewards = rewards - cost
        # diagnostic: average cost on pure-straight steps (r29 counter)
        if not hasattr(self, '_r29_calls'):
            self._r29_calls = 0
            self._r29_cost_sum = 0.0
            self._r29_pure_steps = 0
        self._r29_calls += 1
        threshold = self.cfg.commands.stand_com_threshold
        pure = ((self.commands[:, 0] > threshold)
                & (self.commands[:, 1].abs() <= threshold)
                & (self.commands[:, 2].abs() <= threshold))
        self._r29_pure_steps += int(pure.sum())
        self._r29_cost_sum += float(cost[pure].sum())
        if self._r29_calls % 2000 == 0 and self._r29_pure_steps > 0:
            print('[R29LOG] calls=%d pure_straight_steps=%d avg_rearward_cost_on_pure=%.6f' % (
                self._r29_calls, self._r29_pure_steps,
                self._r29_cost_sum / self._r29_pure_steps), flush=True)
        return obs, privileged, rewards, dones, infos