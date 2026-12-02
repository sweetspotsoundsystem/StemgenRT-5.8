"""Compare the ground-truth and offline-teacher full vocal models."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stemgenrt.vocal_teacher_finetune import main

if __name__=="__main__":
    main()
