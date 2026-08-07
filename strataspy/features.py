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


def extract_patches(seismic, labels, patch_size=11, stride=11, max_patches=None):
    """Extract labeled 3D patches from a seismic cube.

    Design note (patch_size / stride choice)
    -----------------------------------------
    patch_size=11 and stride=11 are the defaults used for this project after
    comparing 11**3 against 25**3 patches. Larger (25**3) windows around thin
    facies classes (classes 4 and 5, which occupy relatively few voxels)
    ended up dominated by the surrounding, much more common class 2, while
    the smaller 11**3 patches stayed more localized to the actual class
    boundary. See the "Patch size experiment" section in README.md for the
    accuracy numbers this conclusion is based on. If you change the dataset
    size or the seismic volume, it is worth re-running that comparison
    rather than assuming these defaults still hold.
    """

    half = patch_size // 2
    seismic_padded = np.pad(seismic, pad_width=half, mode="reflect")

    patches = []
    patch_labels = []

    for i in range(0, seismic.shape[0], stride):
        for j in range(0, seismic.shape[1], stride):
            for k in range(0, seismic.shape[2], stride):
                label = labels[i, j, k]
                if label == 0:
                    # In this dataset, a label value of 0 marks an unlabeled /
                    # background voxel (no facies assigned). We skip these
                    # positions so the model only trains on confidently
                    # labeled examples.
                    continue

                patch = seismic_padded[
                    i : i + patch_size, j : j + patch_size, k : k + patch_size
                ]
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

    # 16 bins is a common default for entropy histograms on small 3D patches:
    # enough bins to capture the shape of the value distribution without
    # each bin becoming too sparse given the limited number of voxels in a
    # 25x25x25 patch (~15,625 values).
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


def extract_features(seismic, labels, patch_size=11, stride=11, max_patches=None):
    """High-level helper that extracts patches and returns model-ready features.

    Returns
    -------
    features : np.ndarray
        2D feature matrix, one row per patch.
    patch_labels : np.ndarray
        Facies label for each row in ``features``.
    metadata : dict
        Small record of how this feature matrix was produced (patch_size,
        stride, number of patches, feature names). Keeping this alongside
        the features makes the interim dataset traceable later -- e.g. when
        comparing runs with different patch sizes, or when reporting results
        in the presentation/README.
    """

    patches, patch_labels = extract_patches(
        seismic,
        labels,
        patch_size=patch_size,
        stride=stride,
        max_patches=max_patches,
    )
    features = build_feature_matrix(patches)

    metadata = {
        "patch_size": patch_size,
        "stride": stride,
        "max_patches": max_patches,
        "n_patches": int(features.shape[0]),
        "n_features": int(features.shape[1]),
        "feature_names": list(FEATURE_NAMES),
        "seismic_shape": tuple(seismic.shape),
    }

    return features, patch_labels, metadata
