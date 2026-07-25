from __future__ import annotations

import numpy as np


FEATURE_NAMES = [
    "mean",
    "std",
    "minimum",
    "maximum",
    "median",
    "q25",
    "q75",
    "energy",
    "abs_mean",
    "abs_std",
    "positive_ratio",
    "gradient_mean",
    "gradient_std",
    "entropy",
    "skewness",
    "kurtosis",
]

#after testing different patch sizes I came to the conclusion that the size 25x25x25 is the most optimal for my current run
def extract_patches(seismic, labels, patch_size=25, stride=25, max_patches=None):
    """Extract labeled 3D patches from a seismic cube."""

    half = patch_size // 2
    seismic_padded = np.pad(seismic, pad_width=half, mode="reflect")

    patches = []
    patch_labels = []

    for i in range(0, seismic.shape[0], stride):
        for j in range(0, seismic.shape[1], stride):
            for k in range(0, seismic.shape[2], stride):
                label = labels[i, j, k]
                if label == 0:
                    continue

                patch = seismic_padded[i : i + patch_size, j : j + patch_size, k : k + patch_size]
                patches.append(patch)
                patch_labels.append(label)

                if max_patches is not None and len(patches) >= max_patches:
                    patches_array = np.asarray(patches)
                    labels_array = np.asarray(patch_labels)
                    print(f"Extracted patches: {patches_array.shape}")
                    print(f"Extracted patch labels: {labels_array.shape}")
                    return patches_array, labels_array

    patches_array = np.asarray(patches)
    labels_array = np.asarray(patch_labels)

    print(f"Extracted patches: {patches_array.shape}")
    print(f"Extracted patch labels: {labels_array.shape}")

    return patches_array, labels_array


def _safe_moment(values, order):
    centered = values - values.mean()
    scale = values.std()
    if scale == 0:
        return 0.0
    return float(np.mean((centered / scale) ** order))


def compute_patch_features(patch):
    """Compute a compact, presentation-friendly feature vector for one patch."""

    values = patch.astype(float).ravel()
    gradients = np.gradient(patch.astype(float))
    gradient_magnitude = np.sqrt(sum(component**2 for component in gradients)).ravel()

    histogram, _ = np.histogram(values, bins=16, density=True)
    histogram = histogram[histogram > 0]
    entropy = float(-(histogram * np.log2(histogram)).sum()) if histogram.size else 0.0

    return np.array(
        [
            float(values.mean()),
            float(values.std()),
            float(values.min()),
            float(values.max()),
            float(np.median(values)),
            float(np.quantile(values, 0.25)),
            float(np.quantile(values, 0.75)),
            float(np.sum(values**2)),
            float(np.mean(np.abs(values))),
            float(np.std(np.abs(values))),
            float(np.mean(values > 0)),
            float(gradient_magnitude.mean()),
            float(gradient_magnitude.std()),
            entropy,
            _safe_moment(values, 3),
            _safe_moment(values, 4) - 3.0,
        ],
        dtype=float,
    )


def build_feature_matrix(patches):
    """Convert patches into a 2D feature matrix."""

    if len(patches) == 0:
        return np.empty((0, len(FEATURE_NAMES)), dtype=float)

    features = np.vstack([compute_patch_features(patch) for patch in patches])
    print(f"Built feature matrix: {features.shape}")
    return features


def extract_features(seismic, labels, patch_size=25, stride=25, max_patches=None):
    """High-level helper that extracts patches and returns model-ready features."""

    patches, patch_labels = extract_patches(
        seismic,
        labels,
        patch_size=patch_size,
        stride=stride,
        max_patches=max_patches,
    )
    features = build_feature_matrix(patches)
    return features, patch_labels
