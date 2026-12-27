"""closed_loop: draft detection-and-action model for the stress-wearable lab.

Research draft. Not a medical device. See docs/DESIGN.md.
"""

from .config import Config
from .pipeline import ClosedLoop

__all__ = ["Config", "ClosedLoop"]
__version__ = "0.1.1.dev0"
