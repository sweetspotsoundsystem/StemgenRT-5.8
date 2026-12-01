"""Fit and evaluate frequency-dependent corrections folded into a trained vocal separator."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stemgenrt.vocal_mask_training import main

if __name__ == "__main__":
    main()
