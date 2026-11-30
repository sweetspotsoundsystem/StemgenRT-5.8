"""Score a fixed four-phase offline target and its aligned stem controls."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stemgenrt.hop_phase_teacher import main

if __name__=="__main__":
    main()
