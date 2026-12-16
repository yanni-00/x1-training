"""exp_002 V1: mirror-augmented slow walk with a stand-start "ice-breaking" sub-slot.

Builds on the 4.6 reward module (reuses its SimContext spec and curriculum
scaffolding) and adds:

  1. 18% of the velocity slot becomes a stand-start sub-slot: random goal
     ``vx in [0.10, 0.42]`` (25% pure pivots ``wz in [-0.8, 0.8]``) held from a
     standing reference frame; its motion-FK reward and latent-BC term are
     replaced by a pure velocity-tracking reward (handled in
     ``WorldModelEnv``/``MultiEncoderAE`` via the hooks set up here).
  2. Low-speed gait gate: ``hypot(vx_out, vy_out) >= 0.08`` or ``|wz_out| >=
     0.25`` replaces the old ``vx >= 0.35`` gate, so the clearance/drag penalty
     also constrains slow starts.
  3. Light body-frame velocity tracking on the remaining velocity slot
     (0.4 vx/vy + 0.25 wz kernels) to break the stand-still attractor, while
     motion slot and FK weights stay untouched.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from supermimic.f46 import Walk46

GROUPS = ("V1",)


def configure(args) -> None:
  """Inject F1 V1 command noise and register the shared SimContext DR event."""
  from mjlab.managers.event_manager import EventTermCfg

  if args.runner.f53_group not in GROUPS:
    raise ValueError(f"F1 V1 需要合法组名 {GROUPS}")
  vel = replace(args.runner.tasks.velocity, command_noise=(0.06, 0.02, 0.12))
  args.runner.tasks = replace(args.runner.tasks, velocity=vel)
  # Reuse 4.6's SimContext spec registration; the Walk53 class below drives it.
  args.runner.f46_group = "S53"
  from supermimic.f46 import allocate_fields

  args.env.events["f46"] = EventTermCfg(mode="startup", func=allocate_fields)


class Walk53(Walk46):
  """4.6 hooks + stand-start sub-slot + low-speed gate + light velocity reward."""

  def __init__(self, runner, actor) -> None:
    super().__init__(runner, actor)
    self.runner = runner
    self.env = runner.env.unwrapped
    B = runner.env.num_envs
    names = getattr(actor, "_task_names")
    slots = actor.slot_ranges(B)
    assert names[:2] == ["motion", "velocity"], names
    lo, hi = slots[names.index("velocity")]
    n = int(round(0.18 * (hi - lo)))
    mask = torch.zeros(B, dtype=torch.bool, device=runner.env.device)
    mask[hi - n:hi] = True
    self.stand_mask = mask
    self.vel_mask = torch.zeros_like(mask)
    self.vel_mask[lo:hi] = True
    self.vel_mask = self.vel_mask & ~mask
    actor._aux_mask = (~mask).float().to(runner.env.device)

  def _cmd(self) -> torch.Tensor:
    return self.runner.wm_env._task_goal_obs["velocity"]

  def gait_only(self, frames, body, reference):
    """Clearance/drag G with the low-speed gate forced on (stand-start envs)."""
    pos, rot, vel, _ = body
    feet = self.feet
    ref_v = reference[2][:, feet, :2].square().sum(-1)
    ref_z = reference[0][:, feet, 2]
    swing = (ref_v > 0.25) & ((ref_z - ref_z.amin(-1, keepdim=True)) > 0.015)
    support = (ref_v < 0.01) & (ref_z < 0.055)
    speed = vel[:, feet, :2].square().sum(-1)
    rz = rot[:, feet, 2]
    base = pos[:, feet, 2] - 0.034 * rz[..., 2]
    toe = base + 0.10 * rz[..., 0]
    heel = base - 0.09 * rz[..., 0]
    clearance = toe.minimum(heel)
    drag = (0.01 - toe).relu() * speed
    return (
      swing * (80.0 * (0.022 - clearance).relu().square() + 1.5 * drag)
      + support * 0.06 * speed
    ).sum(-1)

  def penalty(self, frames, body, reference, before, after, executed, ctx):
    """4.6 penalty with a low-speed gait gate and a light velocity reward."""
    pos, rot, vel, _ = body
    q, dq = before.chunk(2, -1)
    cmd = self._cmd()
    low = (cmd[:, :2].square().sum(-1).sqrt() >= 0.08) | (cmd[:, 2].abs() >= 0.25)
    gate = torch.maximum(self.forward[frames], low.to(self.forward.dtype))

    xy = vel[:, 0, :2].square().sum(-1)
    pitch_lean = rot[:, self.torso, 2, 0].square()
    roll_lean = rot[:, self.torso, 2, 2].square()
    waist_p = after[:, self.waist].square()
    waist_r = after[:, self.waist_roll].square()
    feet = self.feet
    rz = rot[:, feet, 2]
    base = pos[:, feet, 2] - 0.034 * rz[..., 2]
    toe = base + 0.10 * rz[..., 0]
    heel = base - 0.09 * rz[..., 0]
    lifted = (heel - toe).amin(-1).sub(0.01).relu()
    stable = self.gate[frames] * (
      0.5 * xy + 1.5 * pitch_lean + 0.8 * roll_lean
      + 1.8 * waist_p + 0.8 * waist_r + 40.0 * lifted.square()
    )

    ref_v = reference[2][:, feet, :2].square().sum(-1)
    ref_z = reference[0][:, feet, 2]
    swing = (ref_v > 0.25) & ((ref_z - ref_z.amin(-1, keepdim=True)) > 0.015)
    support = (ref_v < 0.01) & (ref_z < 0.055)
    speed = vel[:, feet, :2].square().sum(-1)
    clearance = toe.minimum(heel)
    drag = (0.01 - toe).relu() * speed
    gait = gate * (
      swing * (80.0 * (0.022 - clearance).relu().square() + 1.5 * drag)
      + support * 0.06 * speed
    ).sum(-1)

    gains = self.ctx.mean + ctx * self.ctx.scale
    target = self.dyn.proc(executed)[:, self.legs].clamp(self.bounds[:, 0], self.bounds[:, 1])
    tau = self.kp * gains[:, self.kcol] * (target - q[:, self.legs])
    tau = tau - self.kd * gains[:, self.dcol] * dq[:, self.legs]
    excess = (tau.abs() / self.limit - 0.68).relu()
    mix = excess + 4.0 * excess.square()
    overload = 8.0 * mix.amax(-1) + 4.0 * mix.mean(-1)

    # Light body-frame velocity tracking on the non-stand velocity slot.
    err = cmd[:, :2] - vel[:, 0, :2]
    track = 0.4 * torch.exp(-err.square().sum(-1) / 0.15**2)
    track = track + 0.25 * torch.exp(-(cmd[:, 2] - vel[:, 0, 2]).square() / 0.35**2)
    penalty = gait + self.stand * stable + self.load * overload
    if self.vel_mask.numel() == penalty.shape[0]:
      penalty = penalty - self.vel_mask.to(penalty.dtype) * track / self.env.representation.dt
    stats = torch.stack(
      [gait.mean(), stable.mean(), overload.mean(), tau.abs().amax(), gate.mean()]
    ).detach()
    return penalty, stats

__all__ = ["GROUPS", "Walk53", "configure"]