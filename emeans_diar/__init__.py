"""Native Apple Silicon API. Original implementation lives in .pipeline for reference checks."""
from ediar_mlx import SlotEMeansDiarizer
from ediar_mlx.segments import frames_to_segments
__all__ = ["SlotEMeansDiarizer", "frames_to_segments"]
