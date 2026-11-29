"""LevelHead: deskew before you classify. Training-free page orientation for any model."""
from .backbones import from_labels, load_backbone
from .core import LevelHead, Prediction, as_image, classify_first, quarter_views, rolled_vote
from .deskew import estimate_tilt, level

__all__ = ["LevelHead", "Prediction", "as_image", "classify_first", "estimate_tilt", "from_labels", "level", "load_backbone",
           "quarter_views", "rolled_vote"]
__version__ = "0.2.0"
