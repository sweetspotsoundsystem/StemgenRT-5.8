"""Calibrate compatible vocal continuations against recorded vocals and physical Other."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stemgenrt.vocal_continuation_training import main

if __name__=="__main__":
    main()
