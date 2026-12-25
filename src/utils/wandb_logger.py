"""Backward-compatible re-export of ExperimentLogger (now backed by Comet ML)."""

from .comet_logger import ExperimentLogger

__all__ = ["ExperimentLogger"]
