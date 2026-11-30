"""Train and compare streaming output heads on true stems and offline specialist targets."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stemgenrt.joint_teacher_training import main

if __name__ == "__main__":
    main()
