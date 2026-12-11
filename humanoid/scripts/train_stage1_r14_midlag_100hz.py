"""A: r14 Stage 1 nominal physics, fixed [5,25]/[0,25] ms and 5 ms ankle LPF."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from humanoid.scripts.train_r14_hedge_100hz import main

if __name__ == '__main__':
    main('A')
