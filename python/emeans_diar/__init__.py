"""Compatibility import for the native Apple Silicon port."""
from ediar_mlx import SlotEMeansDiarizer
from ediar_mlx.segments import frames_to_segments
__all__ = ["SlotEMeansDiarizer", "frames_to_segments"]
