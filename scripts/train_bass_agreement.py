"""Fit and evaluate a hop-local, mixture-conditioned correction to streaming Bass."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stemgenrt.bass_agreement_training import main

if __name__ == "__main__":
    main()
