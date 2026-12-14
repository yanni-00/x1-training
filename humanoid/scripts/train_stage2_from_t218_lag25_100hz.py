"""A6000 comparison: T218 weights-only +2000, [5,25]/[0,25]ms +7ms LPF."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from humanoid.scripts.train_stage2_from_t218_100hz import main

if __name__ == '__main__':
    main(variant='lag25')
