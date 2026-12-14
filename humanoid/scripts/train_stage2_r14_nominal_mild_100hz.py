"""B: r14 directly to Stage 2, nominal physics, half-strength actual-ankle penalties."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from humanoid.scripts.train_r14_hedge_100hz import main

if __name__ == '__main__':
    main('B')
