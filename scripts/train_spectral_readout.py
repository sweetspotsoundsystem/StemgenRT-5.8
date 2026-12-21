"""Train, restore and assess the protected source-spectrum readout."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stemgenrt.spectral_readout_training import main


if __name__ == "__main__":
    main()
