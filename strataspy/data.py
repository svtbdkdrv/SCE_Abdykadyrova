import os
import zipfile
import urllib.request
import numpy as np

# Dataset tips & descriptions
DATASET_SIZE_TIPS = {
    "small": "Small subset [100x100x255]. Ideal for quick demos or low-RAM laptops (<= 8 GB RAM).",
    "medium": "Medium subset [200x350x255]. Balanced option for normal laptops (8–16 GB RAM).",
    "full": "Full volume [401x701x255]. Full dataset for high-capacity machines (16+ GB RAM).",
    "train": "Full benchmark training dataset from Zenodo [401x701x255].",
}

SUBSET_SLICES = {
    "small": (slice(0, 100), slice(0, 100), slice(None)),
    "medium": (slice(0, 200), slice(0, 350), slice(None)),
    "full": (slice(None), slice(None), slice(None)),
    "train": (slice(None), slice(None), slice(None)),
}

ZENODO_URL = "https://zenodo.org/records/3755060/files/data.zip?download=1"


def _dataset_files(data_path="data_subsets/"):
    """Return paths to the master seismic and label files."""
    candidates = (
        os.path.join(data_path, "data", "train"),
        os.path.join(data_path, "train"),
        data_path,
    )

    for directory in candidates:
        seismic_file = os.path.join(directory, "train_seismic.npy")
        labels_file = os.path.join(directory, "train_labels.npy")
        if os.path.isfile(seismic_file) and os.path.isfile(labels_file):
            return seismic_file, labels_file

    # Return the canonical location for useful error messages.
    train_dir = os.path.join(data_path, "data", "train")
    return (
        os.path.join(train_dir, "train_seismic.npy"),
        os.path.join(train_dir, "train_labels.npy"),
    )


def available_sizes(data_path="data_subsets/"):
    """Return dataset sizes that are actually available on disk."""
    seismic_file, labels_file = _dataset_files(data_path)
    if not (os.path.isfile(seismic_file) and os.path.isfile(labels_file)):
        return []

    # small/medium/full/train are spatial views of the same master dataset.
    return list(DATASET_SIZE_TIPS.keys())


def describe_dataset_sizes(data_path="data_subsets/"):
    """Display dataset size profiles and hardware recommendations."""
    print("Available dataset size options:")
    for size, tip in DATASET_SIZE_TIPS.items():
        print(f" - {size}: {tip}")


def _safe_extract(zip_ref, output_dir):
    """Extract a ZIP archive while preventing zip-slip path traversal."""
    output_dir = os.path.abspath(output_dir)

    for member in zip_ref.infolist():
        member_path = os.path.abspath(os.path.join(output_dir, member.filename))
        if os.path.commonpath([output_dir, member_path]) != output_dir:
            raise ValueError(f"Unsafe path in ZIP archive: {member.filename}")

    zip_ref.extractall(output_dir)


def download_f3_data_from_zenodo(
    url=ZENODO_URL,
    output_dir="data_subsets/",
    archive_name="data.zip",
):
    """Download and extract the F3 benchmark dataset."""
    os.makedirs(output_dir, exist_ok=True)

    zip_path = os.path.join(output_dir, archive_name)
    seismic_file, labels_file = _dataset_files(output_dir)

    if os.path.isfile(seismic_file) and os.path.isfile(labels_file):
        print("Dataset already present on disk. Skipping download.")
        return

    if not os.path.exists(zip_path):
        print("Downloading F3 dataset from Zenodo...")
        urllib.request.urlretrieve(url, zip_path)
        print("Download complete.")

    print("Extracting archive...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        _safe_extract(zip_ref, output_dir)

    print("Extraction complete.")


def download_f3_data(
    url=ZENODO_URL,
    output_dir="data_subsets/",
    archive_name="data.zip",
):
    """Download and extract the F3 dataset.

    Parameters
    ----------
    url : str
        URL or local file URI of the dataset archive.
    output_dir : str
        Directory where the archive should be downloaded and extracted.
    archive_name : str
        Name of the local archive file.
    """
    return download_f3_data_from_zenodo(
        url=url,
        output_dir=output_dir,
        archive_name=archive_name,
    )


def load_seismic(size="train", data_path="data_subsets/"):
    """Load seismic and label volumes for the requested dataset size."""
    size = size.lower()

    if size not in SUBSET_SLICES:
        raise ValueError(
            f"Invalid size '{size}'. Choose from: {list(SUBSET_SLICES.keys())}"
        )

    # New master-dataset layout
    seismic_file, labels_file = _dataset_files(data_path)

    if os.path.isfile(seismic_file) and os.path.isfile(labels_file):
        seismic = np.load(seismic_file)
        labels = np.load(labels_file)

        spatial_slice = SUBSET_SLICES[size]
        return seismic[spatial_slice], labels[spatial_slice]

    # Backwards-compatible subset layout:
    # data_path/<size>/seismic.npy
    # data_path/<size>/labels.npy
    subset_dir = os.path.join(data_path, size)
    subset_seismic = os.path.join(subset_dir, "seismic.npy")
    subset_labels = os.path.join(subset_dir, "labels.npy")

    if os.path.isfile(subset_seismic) and os.path.isfile(subset_labels):
        return np.load(subset_seismic), np.load(subset_labels)

    raise FileNotFoundError(
        f"Dataset '{size}' not found under '{data_path}'. "
        "Run download_f3_data() first."
    )
