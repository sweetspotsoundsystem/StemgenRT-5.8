"""Run a registered CUDA fit of signed or nonnegative confidence on the spectral correction."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stemgenrt.spectral_confidence_training import main

if __name__=="__main__":
    main()
