"""Score two complete low-rate vocal training runs on the registered artist panels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stemgenrt.vocal_low_rate_repeat import main

if __name__=="__main__":
    main()
