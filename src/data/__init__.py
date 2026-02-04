"""Data handling module for loading and streaming market data."""

from src.data.base import DataHandler
from src.data.csv_handler import CSVDataHandler
from src.data.synthetic import SyntheticDataGenerator

__all__ = [
    "DataHandler",
    "CSVDataHandler",
    "SyntheticDataGenerator",
]
