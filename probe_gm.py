"""GradMotion cloud probe runner for F1 29DOF SuperMimic exp_001."""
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
        print(f"[probe] Installing missing packages: {missing}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--no-input", "-q", *missing]
        )


def run_step(title, cmd):
    print(f"\n========== {title} ==========", flush=True)
    print(f"[cmd] {' '.join(cmd)}", flush=True)
    t0 = time.time()
    res = subprocess.run(cmd, cwd=str(ROOT))
    dt = time.time() - t0
    print(f"[{title}] exit={res.returncode}, elapsed={dt:.2f}s", flush=True)
    return res.returncode, dt


def summarize_eval(path):
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    n = len(m)
    failed = sum(1 for x in m if x.get("failed"))
    q_rmse = [x["q_rmse"] for x in m if "q_rmse" in x]
    margins = [x["min_margin"] for x in m if "min_margin" in x]
    supp = [x["supported"] for x in m if "supported" in x]
    print(
        f"[eval summary] {path}: cases={n}, failed={failed}, "
        f"mean_q_rmse={sum(q_rmse)/len(q_rmse) if q_rmse else float('nan'):.4f}, "
        f"min_margin={min(margins) if margins else float('nan'):.4f}, "
        f"mean_supported={sum(supp)/len(supp) if supp else float('nan'):.4f}",
        flush=True,
    )
    keys = sorted((k for k in (m[0] if m else {}) if k.startswith("wm_step_")),
                  key=lambda s: int(s.split("_")[-1]))
    for k in keys:
        rows = [x[k] for x in m if k in x]
        if not rows:
            continue
        avg = {f: sum(r[f] for r in rows) / len(rows) for f in rows[0]}
        print(f"[eval wm] {k}: z={avg['z']:.4f} tilt_deg={avg['tilt']:.2f} "
              f"vx={avg['vx']:.4f} wz={avg['wz']:.4f} q={avg['q']:.4f}", flush=True)
    fails = sorted(x["steps"] for x in m if x.get("failed"))
    if fails:
        print(f"[eval fail steps] n={len(fails)} min={fails[0]} p50={fails[len(fails)//2]} max={fails[-1]}", flush=True)
        from collections import Counter
        print("[eval fail reasons] " + str(dict(Counter(x.get("reason") for x in m if x.get("failed")))), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage-a-iters", type=int, default=300)
    p.add_argument("--stage-b-iters", type=int, default=30)
    p.add_argument("--out", type=str, default="logs/f1_supermimic_probe")
    p.add_argument("--eval-checkpoint", type=str, default=None)
    p.add_argument("--eval-parts", type=str, default="train,validation")
    p.add_argument("--no-install", action="store_true")
    args = p.parse_args()

    print(f"[probe] python={sys.executable}", flush=True)
    print(f"[probe] cwd={os.getcwd()}, root={ROOT}", flush=True)
    env_keys = sorted(
        k for k in os.environ if any(t in k.upper() for t in ("GM", "FLUX", "CUDA", "LOG", "MODEL", "OUTPUT"))
    )
    print(f"[probe] env_keys={env_keys}", flush=True)

    if not args.no_install:
        ensure_packages([("mujoco", "mujoco"), ("scipy", "scipy>=1.11"), ("onnx", "onnx>=1.16"), ("onnxruntime", "onnxruntime>=1.18"), ("onnxscript", "onnxscript>=0.2")])

    import mujoco
    import torch

    cuda_ok = torch.cuda.is_available()
    dev = "cuda" if cuda_ok else "cpu"
    print(
        f"[probe] torch={torch.__version__}, cuda={cuda_ok}, "
        f"gpu={torch.cuda.get_device_name(0) if cuda_ok else 'none'}, "
        f"mujoco={mujoco.__version__}",
        flush=True,
    )

    # Verify baked robot.xml loads cleanly in real MuJoCo
    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "robot.xml"))
    print(f"[probe] robot.xml loaded: nq={m.nq}, nv={m.nv}, nbody={m.nbody}, ngeom={m.ngeom}", flush=True)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    if args.eval_checkpoint:
        for part in args.eval_parts.split(","):
            tag = "a_train" if part == "train" else "a_val"
            rc, _ = run_step(
                f"EVAL {part}",
                [sys.executable, "train.py", "eval", "--checkpoint", args.eval_checkpoint,
                 "--part", part, "--out", str(out / tag), "--device", dev],
            )
            if rc != 0:
                sys.exit(rc)
            summarize_eval(out / tag / "metrics.json")
        print("[probe] EVAL ONLY DONE", flush=True)
        return

    # 1. Self-check on CPU and CUDA
    rc, _ = run_step("CHECK CPU", [sys.executable, "train.py", "check", "--device", "cpu"])
    if rc != 0:
        sys.exit(rc)
    if cuda_ok:
        rc, _ = run_step("CHECK CUDA", [sys.executable, "train.py", "check", "--device", "cuda"])
        if rc != 0:
            sys.exit(rc)

    # 2. Bounded Stage-A probe
    stage_a_dir = out / "stage_a"
    rc, dt_a = run_step(
        f"STAGE A PROBE ({args.stage_a_iters} iters)",
        [sys.executable, "train.py", "A", "--iterations", str(args.stage_a_iters), "--out", str(stage_a_dir), "--device", dev],
    )
    if rc != 0:
        sys.exit(rc)
    print(f"[probe] Stage A throughput: {dt_a / max(args.stage_a_iters, 1):.3f} s/iter ({args.stage_a_iters / max(dt_a, 1e-6):.2f} iter/s)", flush=True)

    # 3. Stage-A Eval (train + val)
    for part, tag in (("train", "a_train"), ("validation", "a_val")):
        ev_dir = out / tag
        rc, _ = run_step(
            f"EVAL STAGE A ({part})",
            [sys.executable, "train.py", "eval", "--checkpoint", str(stage_a_dir / "latest.pt"), "--part", part, "--out", str(ev_dir), "--device", dev],
        )
        if rc != 0:
            sys.exit(rc)
        summarize_eval(ev_dir / "metrics.json")

    # 4. Optional Stage-B end-to-end smoke + ONNX export (non-fatal if early Stage A has no teacher pairs yet)
    if args.stage_b_iters > 0:
        stage_b_dir = out / "stage_b_smoke"
        rc_b, dt_b = run_step(
            f"STAGE B SMOKE ({args.stage_b_iters} iters)",
            [
                sys.executable, "train.py", "B",
                "--checkpoint", str(stage_a_dir / "latest.pt"),
                "--iterations", str(args.stage_b_iters),
                "--out", str(stage_b_dir),
                "--device", dev,
            ],
        )
        if rc_b == 0 and (stage_b_dir / "latest.pt").exists():
            print(f"[probe] Stage B smoke throughput: {dt_b / max(args.stage_b_iters, 1):.3f} s/iter", flush=True)
            b_val_dir = out / "b_val_smoke"
            rc_bv, _ = run_step(
                "EVAL STAGE B SMOKE",
                [sys.executable, "train.py", "eval", "--checkpoint", str(stage_b_dir / "latest.pt"), "--part", "validation", "--out", str(b_val_dir), "--device", dev],
            )
            if rc_bv == 0:
                summarize_eval(b_val_dir / "metrics.json")
            exp_dir = out / "exported_smoke"
            run_step(
                "EXPORT ONNX SMOKE",
                [sys.executable, "train.py", "export", "--checkpoint", str(stage_b_dir / "latest.pt"), "--out", str(exp_dir)],
            )
        else:
            print("[probe] Stage B smoke skipped/incomplete (expected if 300-iter Stage A has not reached tracking_gate yet).", flush=True)

    print("\n[probe] ALL PROBE STEPS FINISHED SUCCESSFULLY.", flush=True)


if __name__ == "__main__":
    main()
