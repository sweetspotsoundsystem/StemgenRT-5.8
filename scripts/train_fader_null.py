"""Train, replay, and assess matched fader edits on the registered CUDA device."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stemgenrt.fader_training import main

if __name__=="__main__":
    main()
