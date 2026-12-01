import pandas as pd
import pytest
from src.data.validate_data import validate_dataset

def test_dataset_validity():
    """Test automatique pour vérifier que le dataset respecte les règles métier."""
    assert validate_dataset("data/processed/football_shots.csv") == True