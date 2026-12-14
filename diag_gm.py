"""GM diagnostic runner: pure-PD reference tracking and joint-rate statistics.

Import-light at module level on purpose: the GM SDK imports the entry script
before the job starts, so torch/mujoco must only be imported inside main().
"""
import argparse
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def ensure_packages(pkgs):
    missing = []
    for mod, pip_name in pkgs:
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(pip_name)
    if missing:
        print(f"[diag] installing {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-input", "-q", *missing])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ticks", type=int, default=300)
    p.add_argument("--out", type=str, default="logs/f1_diag")
    args = p.parse_args()
    ensure_packages([("mujoco", "mujoco"), ("scipy", "scipy>=1.11")])

    import tempfile
    import numpy as np
    import torch
    from runtime import Plant, split
    from networks import Sensors
    from physics import names

    opt = json.loads((ROOT / "settings.json").read_text(encoding="utf8"))
    opt["batch"] = 2
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[diag] torch={torch.__version__} cuda={torch.cuda.is_available()}", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        env = Plant(Path(tmp) / "robot.xml", opt, dev, "train")
        print(f"[diag] joints={len(env.i)} clips={len(env.clips)}", flush=True)

        def pick(pred):
            for r, ref in env.clips:
                if pred(r):
                    return r, ref
            raise SystemExit("no clip matched")

        cases = [("stand", pick(lambda r: r["group"] == "静立")),
                 ("walk", pick(lambda r: r["group"].startswith("直行")))]

        def pd_track(tag, r, ref, armature):
            env.m.dof_armature[env.j] = armature
            env.reset(ref[0])
            rates, fail = [], None
            for i in range(min(args.ticks, len(ref) - 1)):
                x, forbidden = env.step(ref[i + 1][18:47].numpy())
                rates.append(x[47:].numpy())
                S, _ = env.sensor.torso(x[None].to(env.dev))
                h, up = float(x[2]), float(S[0, 2, 2])
                if forbidden or h < opt["fall_height"] or up < opt["upright_cos"]:
                    fail = dict(step=i, forbidden=bool(forbidden), height=h, upright=up)
                    break
            rates = np.array(rates)
            mx = np.abs(rates).max(0)
            rms = np.sqrt((rates ** 2).mean(0))
            top = np.argsort(-mx)[:8]
            print(f"[diag] {tag} armature={armature} steps={len(rates)} fail={fail}", flush=True)
            for k in top:
                print(f"[diag]   {names[k]:>24s} max|dq|={mx[k]:8.2f} rms={rms[k]:7.2f}", flush=True)
            return mx, rms, fail

        for tag, (r, ref) in cases:
            for armature in (0.0, 0.01, 0.05):
                pd_track(tag, r, ref, armature)

        # Zero-action closed loop (training-data proxy): report survival only.
        class Zero(torch.nn.Module):
            def forward(self, h, c, mt=False):
                return torch.zeros(h.shape[0], 29, device=h.device)

        for tag, (r, ref) in cases:
            ep = env.collect(Zero(), True, clip=(r, ref))
            print(f"[diag] zero-policy {tag} steps={ep['steps']} failed={ep['failed']}", flush=True)

    print("[diag] DONE", flush=True)


if __name__ == "__main__":
    main()
