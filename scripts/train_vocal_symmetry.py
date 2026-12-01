"""Train single-pass vocal students and measure polarity and stereo-exchange projections."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stemgenrt.vocal_symmetry_training import main

if __name__=="__main__":
    main()
