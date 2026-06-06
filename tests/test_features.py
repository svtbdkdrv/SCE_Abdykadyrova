import numpy as np
from strataspy.features import extract_patches


def test_extract_patches_shape():
    """Test that extract_patches returns correct shapes."""
    # Create fake seismic data and labels
    seismic = np.random.rand(50, 50, 50)
    labels = np.zeros((50, 50, 50))
    labels[25, 25, 25] = 1  # one valid label
    
    patches, patch_labels = extract_patches(seismic, labels, patch_size=25, stride=25)
    
    assert patches.shape[1] == 25
    assert patches.shape[2] == 25
    assert patches.shape[3] == 25
    assert len(patches) == len(patch_labels)


def test_extract_patches_ignores_zero_labels():
    """Test that patches with label 0 are ignored."""
    seismic = np.random.rand(50, 50, 50)
    labels = np.zeros((50, 50, 50))  # all zeros = no valid patches
    
    patches, patch_labels = extract_patches(seismic, labels, patch_size=25, stride=25)
    
    assert len(patches) == 0