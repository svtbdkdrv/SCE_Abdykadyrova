import numpy as np
import os
import pytest
from strataspy.data import load_seismic


def test_load_seismic_returns_two_arrays(tmp_path):
    """Test that load_seismic returns seismic and labels arrays."""
    # Create fake data files
    size = "medium"
    data_dir = tmp_path / size
    data_dir.mkdir()
    
    fake_seismic = np.random.rand(10, 10, 10)
    fake_labels = np.zeros((10, 10, 10))
    
    np.save(data_dir / "seismic.npy", fake_seismic)
    np.save(data_dir / "labels.npy", fake_labels)
    
    seismic, labels = load_seismic(size=size, data_path=str(tmp_path) + "/")
    
    assert seismic.shape == (10, 10, 10)
    assert labels.shape == (10, 10, 10)


def test_load_seismic_wrong_path():
    """Test that load_seismic raises error if path does not exist."""
    with pytest.raises(Exception):
        load_seismic(size="medium", data_path="nonexistent_path/")