"""Compatibility entry point for the native browser demo."""
import sys
from ediar_mlx.cli import main
if __name__ == "__main__":
    sys.argv.insert(1, "serve")
    main()
