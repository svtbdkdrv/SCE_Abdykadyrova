import numpy as np
from strataspy.features import FEATURE_NAMES, build_feature_matrix, compute_patch_features, extract_patches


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


def test_compute_patch_features_returns_expected_length():
    """The engineered feature vector should have a stable size."""

    patch = np.random.rand(25, 25, 25)
    features = compute_patch_features(patch)

    assert features.shape == (len(FEATURE_NAMES),)


def test_build_feature_matrix_matches_patch_count():
    """Feature matrix should have one row per patch."""

    patches = np.random.rand(4, 25, 25, 25)
    feature_matrix = build_feature_matrix(patches)

    assert feature_matrix.shape == (4, len(FEATURE_NAMES))