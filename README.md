# StrataSpy

StrataSpy is a Python package for geological facies classification on the F3 seismic benchmark dataset.

The final version of this project is structured as an end-to-end workflow:

1. download or load the dataset
2. extract labeled 3D patches
3. engineer numeric features from each patch
4. split and scale the feature matrix
5. train Random Forest and SVM classifiers
6. evaluate predictions with metrics and confusion matrices
7. visualize seismic slices and model results

## What the package does

The package reproduces the F3 facies classification benchmark using traditional machine learning on 3D seismic cubes.

It now includes:

- safe dataset download and extraction helpers
- patch extraction from labeled seismic volumes
- feature engineering from each patch
- model training utilities for Random Forest and SVM
- evaluation helpers with accuracy, reports, and normalized confusion matrices
- presentation-ready visualizations for seismic slices, label distribution, and model performance

## Workflow

The main orchestration entry point is `strataspy.workflow.run_end_to_end_workflow()`.

Example:

```python
from strataspy.workflow import run_end_to_end_workflow

results = run_end_to_end_workflow(
    size="medium",
    data_path="data_subsets/",
    show_plots=True,
)
```

If your data is stored as a zip archive, you can extract it first with `strataspy.data.download_f3_data()`.

If you want to get the official benchmark data directly from Zenodo, use:

```python
from strataspy.data import download_f3_data_from_zenodo

download_f3_data_from_zenodo(output_dir="data")
```

This downloads the `data.zip` archive from the F3 benchmark record on Zenodo and unpacks it for you.

## Dataset Size Guide

You can choose the dataset size depending on your computer:

- **small**: best for quick tests, low-RAM laptops, and demo runs
- **medium**: a balanced option for most laptops
- **data / full**: best for final experiments on a stronger machine

Simple rule:

- use **small** if your laptop RAM is low or you want a fast check
- use **medium** if you want a realistic but still manageable run
- use **full** only if your machine can handle a larger workload

Example:

```python
from strataspy.workflow import run_end_to_end_workflow

run_end_to_end_workflow(size="small", data_path="data_subsets/", show_plots=True)
```

If you are not sure which sizes are already downloaded, call `strataspy.describe_dataset_sizes()` to print the tips above along with which sizes are already on disk.

## Patch Size Experiment

The default `patch_size=11, stride=11` used in `features.py` were not picked arbitrarily -- they came out of a comparison done in the exploratory tutorial notebook (`notebooks/`).

**What was compared:** an 11³ patch size against a 25³ patch size, on the "medium" dataset subset.

**Why 11³ was chosen for the final result:** larger (25³) windows around thin facies classes (classes 4 and 5, which occupy relatively few voxels) ended up dominated by the surrounding, much more common class 2. Smaller patches stayed more localized to the actual class boundary.

**Results with the 11³ patch size (validation set):**

| Model | Accuracy |
|---|---|
| Random Forest | 82.34% |
| SVM | 74.72% |

**Final held-out test accuracy:** 65%. The drop from validation to the held-out test set is expected and is itself a useful, honest data point: it shows the validation numbers alone would have overstated how well the model generalizes.

### Held-out test set

A **held-out test set** is a portion of the dataset kept separate from training.  
It is **not used** to fit the model, tune parameters, or select features.  
After training, the model is evaluated on this unseen subset to estimate how well it generalizes to new data.

In StrataSpy, the held-out test set is created by splitting the extracted patch dataset into training and test parts, typically using an 80/20 split.

<div class="alert alert-block alert-warning">
<b>Note:</b> This comparison was run once, on one dataset subset, informally rather than as a systematic grid search. Treat the 11³ choice as an empirically motivated default, not a rigorously proven optimum. See <code>notebooks/</code> for the original code and full write-up.
</div>

<div class="alert alert-block alert-warning">
<b>Note on reproducing these exact numbers:</b> The 82.34% / 74.72% / 65% results above were produced by the feature engineering used in the exploratory notebook (<code>notebooks/</code>): 14 hand-crafted features per patch, including two GLCM/Haralick texture features (contrast, homogeneity) computed with <code>skimage.feature.graycomatrix</code>. The <code>strataspy.features</code> module in the installable package is a rewritten, dependency-lighter version of this feature engineering -- it computes a different 16-feature set (adds quartiles, absolute-value statistics, a positive-value ratio, and histogram-based entropy; it does not include GLCM texture features). Running <code>run_end_to_end_workflow()</code> with the package's own feature engineering is therefore not guaranteed to reproduce these exact numbers, even with the same <code>patch_size</code> and <code>stride</code>. The package's feature set follows the same design goals (statistical, gradient/texture, and shape-of-distribution features per patch) but is not a line-for-line port of the notebook's <code>extract_statistical_features()</code>. If exact reproduction of these numbers via the package is required, either re-run the notebook directly, or extend <code>strataspy/features.py</code> to add the GLCM-based features (this would add <code>scikit-image</code> as a dependency).
</div>

The project is designed to run on a normal student laptop for the smaller subsets.

- **Recommended for small/medium subsets:** 8 GB RAM or more
- **Recommended for the full dataset:** 16 GB RAM or more
- **Python version:** 3.10+
- **Main dependencies:** NumPy, scikit-learn, Matplotlib, Seaborn, SciPy

Before running the code, install the package with:

```bash
pip install -e .
```

This project also uses a fixed random seed so the results are easier to reproduce.

**Hardware used to produce the results reported in this project:** MacBook Pro (Apple M3), 24 GB RAM, macOS.

## Why This Project?

The need behind this work is simple: seismic facies classification is important, but raw seismic data is large and hard to interpret manually.

This package provides a solution by:

- downloading the benchmark data safely
- converting raw seismic cubes into model-ready patches and features
- training two classical machine learning models
- evaluating them with clear metrics
- showing the results visually

In short, the package turns a large seismic volume into a complete and reproducible machine learning workflow.

## Reproducibility and Best Practices

To keep the project clear and trustworthy, we follow a few simple rules:

- use the same controlled vocabulary throughout the notebook and README
- record the dataset size, data path, and model settings
- keep dependency versions fixed in `pyproject.toml`
- use a random seed so results can be reproduced
- check intermediate outputs, not only the final accuracy
- verify data source and file names before training
- mention hardware limits when presenting results

These habits make the work easier to repeat, review, and present.

## Beginner Guide

If you are new to this project, here is the simplest way to understand it:

- `data.py` gets the data onto your computer and loads the `.npy` files.
- `features.py` turns each small 3D patch into numbers the model can learn from.
- `models.py` splits the data and trains the classifiers.
- `evaluation.py` checks how well the models did.
- `visualization.py` draws the seismic plots and confusion matrices.
- `workflow.py` connects everything into one complete run.

The idea is:

1. start with raw seismic data,
2. cut it into labeled pieces,
3. convert those pieces into features,
4. train machine learning models,
5. measure performance,
6. and show the results visually.

In simple words, the project learns patterns from seismic cubes and tries to predict facies labels.

## Glossary

This project uses a few important terms. Here is the simple meaning of each one:

- **Seismic volume**: the full 3D block of seismic measurements.
- **Voxel**: one small 3D point inside the seismic volume, like a pixel in 3D.
- **Facies**: a geological rock type or sedimentary unit.
- **Label**: the facies class assigned to a voxel.
- **Patch**: a small 3D cube cut from the larger seismic volume.
- **Patch extraction**: cutting many small 3D cubes from the larger seismic volume.
- **Stride**: the step size used when moving across the data to extract the next patch.
- **Feature engineering**: the process of turning raw seismic patches into useful numerical features for machine learning.
- **Feature**: a number computed from a patch, such as mean, standard deviation, or texture.
- **Feature matrix**: a table where each row is one patch and each column is one feature.
- **Statistical feature**: a value that summarizes a patch, like mean, standard deviation, min, or max.
- **Texture feature**: a value that describes patterns or structure inside a patch.
- **Gradient feature**: a value that describes how quickly the seismic signal changes.
- **Standardization**: scaling features so they have a comparable range before model training.
- **Training set**: the data used to teach the model.
- **Test set**: the data used only to check final performance.
- **Class imbalance**: when some facies classes have much more data than others.
- **Random Forest**: a stochastic ensemble model made from many decision trees; each tree sees a different sample of the data.
- **Support Vector Machine (SVM)**: a classification model that finds the best boundary between classes.
- **Accuracy**: the percentage of predictions the model got right.
- **Confusion matrix**: a table that shows which classes were predicted correctly and which were confused.
- **Random seed**: a fixed number used to make random operations repeatable, so results are easier to reproduce.

These terms are used consistently throughout the notebook, README, and code so the project and the presentation stay clear and precise.

## Visuals

The project includes exploratory and result visualizations:

- seismic inline, crossline, and time/depth slices (`plot_seismic_slices`)
- the same slices with a facies overlay: translucent class colors, green boundary contours, and class numbers (`plot_seismic_slices_with_facies`) -- adapted from the exploratory notebook
- facies label distribution
- normalized confusion matrices for Random Forest and SVM

Example figures are stored in `docs/images/`.

![Seismic Section](docs/images/seismic_cut.png)

![Confusion Matrix](docs/images/confusion_matrix.png)

## Code structure

- `strataspy/data.py` — dataset download, extraction, and loading helpers
- `strataspy/features.py` — patch extraction and feature engineering (16 features per patch: statistical, gradient, and distribution-shape features -- see `FEATURE_NAMES`; this is a rewritten, dependency-lighter version of the notebook's feature engineering, see the note in "Patch Size Experiment" above)
- `strataspy/models.py` — train/test split, scaling, Random Forest, and SVM
- `strataspy/evaluation.py` — accuracy, reports, and confusion matrices
- `strataspy/visualization.py` — seismic and result plotting helpers
- `strataspy/workflow.py` — full end-to-end workflow for demos and presentation
- `notebooks/` — the original exploratory tutorial notebook. It documents the step-by-step research process (including the patch size experiment above, and the 14-feature/GLCM-based feature engineering that produced the reported accuracy numbers); the `strataspy/` package is a cleaned, reusable reimplementation of the same overall workflow.

## Testing

The repository includes unit tests for:

- data loading and archive extraction
- feature engineering and patch extraction
- model evaluation (accuracy and confusion matrices)
- workflow orchestration
- visualization helpers

Run them with:

```bash
pytest
```
## Verification: fresh-clone check

Passing tests locally only proves the code works on the machine that already has everything set up. To confirm the package actually works for someone new (e.g. a grader who has never touched this project), we verified it end-to-end on a completely fresh copy:

```bash
cd /tmp
git clone https://gitlab.dennishomelab.com/sveta/sce_abdykadyrova.git test_clone
cd test_clone
pip install -e .
pytest
```
This clones the repository from GitLab into a brand-new folder (not using any local files), installs the package from scratch, and runs the full test suite. If anything had been edited locally but never committed/pushed, this step would fail even though the local copy looked fine.

## Install

```bash
pip install -e .
```
Result: `pip install -e .` succeeded, and all 20 tests passed on the fresh clone. `ruff check .` also reported no issues. This confirms the version on GitLab -- not just the local working copy -- is complete and functional.


## Reference

Alaudah et al. (2019). A machine-learning benchmark for facies classification.

Paper: https://arxiv.org/abs/1901.07659

## Author

Sveta Abdykadyrova
