"""Verify matched training and score fixed objective contrasts in the streaming vocal separator."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stemgenrt.vocal_objective_evaluation import main

if __name__ == "__main__":
    main()
