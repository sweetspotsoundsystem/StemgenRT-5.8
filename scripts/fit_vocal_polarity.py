"""Fit a single-pass vocal polarity correction and score the registered artists."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stemgenrt.vocal_polarity_training import main

if __name__ == "__main__":
    main()
