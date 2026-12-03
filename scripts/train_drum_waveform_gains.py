"""Fit and evaluate a folded waveform decoder on the existing independent drums model."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stemgenrt.drum_waveform_training import main

if __name__ == "__main__":
    main()
