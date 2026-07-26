from __future__ import annotations

import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ZENODO_RECORD_URL = "https://zenodo.org/records/3755060"
ZENODO_DATA_URL = "https://zenodo.org/records/3755060/files/data.zip?download=1"

# Beginner-friendly guidance for choosing a dataset size. Keys must match the
# subfolder names created after extracting the F3 archive (e.g. "small",
# "medium", "full"). Add/adjust entries here if the archive uses different
# folder names.
DATASET_SIZE_TIPS: dict[str, str] = {
    "small": (
        "Small subset. Use this if your laptop has limited RAM (<= 8 GB) "
        "or you just want a quick demo/test run. Fastest to load and process."
    ),
    "medium": (
        "Medium subset. A good default for a normal laptop (about 8-16 GB RAM). "
        "Balances realistic results with reasonable runtime."
    ),
    "full": (
        "Full dataset. Use this only on a stronger machine (16+ GB RAM, "
        "ideally a desktop or server). Slowest to load and process, but "
        "gives the most complete results."
    ),
}


def describe_dataset_sizes(data_path: str = "data_subsets/") -> None:
    """Print beginner-friendly tips for each dataset size.

    Marks which sizes are already downloaded (available on disk) versus
    which ones are only documented but not yet present.
    """

    downloaded = set(available_sizes(data_path))

    print("Available dataset size options:")
    for size, tip in DATASET_SIZE_TIPS.items():
        status = "downloaded" if size in downloaded else "not downloaded yet"
        print(f"- {size} ({status}): {tip}")


def _safe_extract(zip_file: zipfile.ZipFile, destination: Path) -> None:
    """Extract a zip archive while preventing path traversal."""

    destination = destination.resolve()
    for member in zip_file.infolist():
        member_path = (destination / member.filename).resolve()
        if destination not in member_path.parents and member_path != destination:
            raise ValueError(f"Unsafe path in archive: {member.filename}")
    zip_file.extractall(destination)


def download_f3_data(
    url: str,
    output_dir: str = "data_subsets",
    archive_name: str = "f3_dataset.zip",
    overwrite: bool = False,
) -> Path:
    """Download and extract an F3 dataset archive.

    The function supports regular HTTP(S) URLs as well as local file URIs,
    which makes it easy to test without network access.
    """

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    archive_path = output_path / archive_name
    if archive_path.exists() and not overwrite:
        with zipfile.ZipFile(archive_path) as zip_file:
            _safe_extract(zip_file, output_path)
        return output_path

    with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tmp_file:
        temp_archive = Path(tmp_file.name)

    try:
        urllib.request.urlretrieve(url, temp_archive)
        shutil.copy2(temp_archive, archive_path)

        with zipfile.ZipFile(archive_path) as zip_file:
            _safe_extract(zip_file, output_path)
    finally:
        if temp_archive.exists():
            temp_archive.unlink()

    return output_path


def download_f3_data_from_zenodo(output_dir: str = "data") -> Path:
    """Download the official F3 benchmark data archive from Zenodo.

    This is the simplest option for beginners: run one function and the data
    will be downloaded, saved, and extracted into the chosen folder.
    """

    return download_f3_data(
        ZENODO_DATA_URL, output_dir=output_dir, archive_name="data.zip"
    )


def load_seismic(size: str = "medium", data_path: str = "data_subsets/"):
    """Load seismic data and labels for a chosen subset size.

    If you are not sure which size to pick, call
    ``describe_dataset_sizes(data_path)`` first for RAM/speed guidance
    (e.g. "small" for a low-RAM laptop, "full" only for a strong machine).
    """

    base_path = Path(data_path) / size
    seismic_path = base_path / "seismic.npy"
    labels_path = base_path / "labels.npy"

    if not seismic_path.exists() or not labels_path.exists():
        found = available_sizes(data_path)
        tip = DATASET_SIZE_TIPS.get(size)
        message = [f"Could not find dataset size '{size}' in '{data_path}'."]
        if tip:
            message.append(f"Tip for '{size}': {tip}")
        if found:
            message.append(f"Sizes currently on disk: {', '.join(found)}.")
        else:
            message.append(
                "No dataset sizes found on disk yet. Download data first, e.g. "
                "with download_f3_data_from_zenodo()."
            )
        message.append("Call describe_dataset_sizes() for tips on all sizes.")
        raise FileNotFoundError(" ".join(message))

    seismic = np.load(seismic_path)
    labels = np.load(labels_path)

    print(f"Loaded {size} dataset: {seismic.shape}")

    return seismic, labels


def available_sizes(data_path: str = "data_subsets/") -> list[str]:
    """Return subset sizes present on disk."""

    base_path = Path(data_path)
    if not base_path.exists():
        return []

    sizes: list[str] = []
    for entry in base_path.iterdir():
        if (
            entry.is_dir()
            and (entry / "seismic.npy").exists()
            and (entry / "labels.npy").exists()
        ):
            sizes.append(entry.name)
    return sorted(sizes)
