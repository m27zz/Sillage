"""Sillage : moteur de mesure de la performance, de la viralité, de l'influence et de l'impact informationnel."""

from .config import Config
from .engine import Engine, Results
from .schema import Dataset

__all__ = ["Config", "Dataset", "Engine", "Results"]
