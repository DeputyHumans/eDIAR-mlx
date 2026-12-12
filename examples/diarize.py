"""Run the native engine; use --offline for whole-recording inference."""
import sys
from ediar_mlx.cli import main
if __name__ == "__main__":
    sys.argv.insert(1, "diarize")
    main()
