from importlib.metadata import version

__version__ = version("strataspy")

from .data import (
    DATASET_SIZE_TIPS as DATASET_SIZE_TIPS,
)
from .data import (
    available_sizes as available_sizes,
)
from .data import (
    describe_dataset_sizes as describe_dataset_sizes,
)
from .data import (
    download_f3_data as download_f3_data,
)
from .data import (
    download_f3_data_from_zenodo as download_f3_data_from_zenodo,
)
from .data import (
    load_seismic as load_seismic,
)
from .evaluation import evaluate_model as evaluate_model
from .evaluation import get_confusion_matrix as get_confusion_matrix
from .features import (
    FEATURE_NAMES as FEATURE_NAMES,
)
from .features import (
    build_feature_matrix as build_feature_matrix,
)
from .features import (
    compute_patch_features as compute_patch_features,
)
from .features import (
    extract_features as extract_features,
)
from .features import (
    extract_patches as extract_patches,
)
from .models import split_and_scale as split_and_scale
from .models import train_random_forest as train_random_forest
from .models import train_svm as train_svm
from .visualization import plot_confusion_matrices as plot_confusion_matrices
from .visualization import plot_label_distribution as plot_label_distribution
from .visualization import plot_seismic_slices as plot_seismic_slices
from .visualization import (
    plot_seismic_slices_with_facies as plot_seismic_slices_with_facies,
)
from .workflow import run_end_to_end_workflow as run_end_to_end_workflow
