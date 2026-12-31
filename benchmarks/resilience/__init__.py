"""Compare a healthy service with one planned pool withdrawal at a time."""

from .fleet_report import analyze_fleet
from .report import analyze

__all__ = ["analyze", "analyze_fleet"]
