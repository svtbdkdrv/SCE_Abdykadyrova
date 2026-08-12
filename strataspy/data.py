import os
import zipfile
import urllib.request
import numpy as np

# Dataset tips & descriptions
DATASET_SIZE_TIPS = {
    "small": "Small subset [100x100x255]. Ideal for quick demos or low-RAM laptops (<= 8 GB RAM).",
    "medium": "Medium subset [200x350x255]. Balanced option for normal laptops (8–16 GB RAM).",
    "full": "Full volume [401x701x255]. Full dataset for high-capacity machines (16+ GB RAM).",
    "train": "Full benchmark training dataset from Zenodo [401x701x255]."
}

# Dynamic spatial bounding boxes for slicing on the fly
SUBSET_SLICES = {
    "small": (slice(0, 100), slice(0, 100), slice(None)),
    "medium": (slice(0, 200), slice(0, 350), slice(None)),
    "full": (slice(None), slice(None), slice(None)),
    "train": (slice(None), slice(None), slice(None)),
}

ZENODO_URL = "https://zenodo.org/records/3360981/files/data.zip?download=1"


def available_sizes():
    """Returns available dataset size profiles."""
    return list(DATASET_SIZE_TIPS.keys())


def describe_dataset_sizes(data_path="data_subsets/data"):
    """Displays available dataset size profiles and hardware recommendations."""
    print("Available dataset size options:")
    for size, tip in DATASET_SIZE_TIPS.items():
        print(f" - {size}: {tip}")


def download_f3_data_from_zenodo(output_dir="data_subsets/"):
    """Downloads and extracts the F3 benchmark dataset from Zenodo if not present."""
    os.makedirs(output_dir, exist_ok=True)
    zip_path = os.path.join(output_dir, "data.zip")
    extracted_check = os.path.join(output_dir, "data", "train", "train_seismic.npy")

    if os.path.exists(extracted_check):
        print("Dataset already present on disk. Skipping download.")
        return

    if not os.path.exists(zip_path):
        print(f"Downloading F3 dataset from Zenodo...")
        urllib.request.urlretrieve(ZENODO_URL, zip_path)
        print("Download complete.")

    print("Extracting archive...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(output_dir)
    print("Extraction complete.")


def download_f3_data(output_dir="data_subsets/"):
    """Alias for download_f3_data_from_zenodo."""
    download_f3_data_from_zenodo(output_dir=output_dir)


def load_seismic(size="train", data_path="data_subsets/data"):
    """Loads seismic and label volumes, dynamically cropping by requested size."""
    size = size.lower()
    if size not in SUBSET_SLICES:
        raise ValueError(f"Invalid size '{size}'. Choose from: {list(SUBSET_SLICES.keys())}")

    train_dir = os.path.join(data_path, "train")
    seismic_file = os.path.join(train_dir, "train_seismic.npy")
    labels_file = os.path.join(train_dir, "train_labels.npy")

    # Direct fallback if raw files were extracted directly into data_path
    if not os.path.exists(seismic_file):
        seismic_file_alt = os.path.join(data_path, "train_seismic.npy")
        labels_file_alt = os.path.join(data_path, "train_labels.npy")
        if os.path.exists(seismic_file_alt):
            seismic_file = seismic_file_alt
            labels_file = labels_file_alt
        else:
            raise FileNotFoundError(
                f"Master dataset not found at '{seismic_file}'. Run download_f3_data_from_zenodo() first."
            )

    seismic = np.load(seismic_file)
    labels = np.load(labels_file)

    spatial_slice = SUBSET_SLICES[size]
    return seismic[spatial_slice], labels[spatial_slice]