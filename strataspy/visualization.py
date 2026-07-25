import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_seismic_slices(seismic, labels=None, x_index=None, y_index=None, z_index=None):
    """Plot representative inline, crossline, and time/depth slices."""

    x_index = seismic.shape[0] // 2 if x_index is None else x_index
    y_index = seismic.shape[1] // 2 if y_index is None else y_index
    z_index = seismic.shape[2] // 2 if z_index is None else z_index

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    slices = [
        (seismic[x_index, :, :], f"Inline slice x={x_index}"),
        (seismic[:, y_index, :], f"Crossline slice y={y_index}"),
        (seismic[:, :, z_index], f"Time/depth slice z={z_index}"),
    ]

    for axis, (slice_data, title) in zip(axes, slices):
        image = axis.imshow(slice_data.T, cmap="seismic", origin="lower", aspect="auto")
        axis.set_title(title, fontweight="bold")
        axis.set_xlabel("Trace index")
        axis.set_ylabel("Sample index")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    if labels is not None:
        fig.suptitle("Seismic slices with facies context", fontweight="bold")

    plt.tight_layout()
    return fig, axes


def plot_label_distribution(labels):
    """Plot the distribution of facies labels."""

    unique_labels, counts = np.unique(labels[labels != 0], return_counts=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(unique_labels.astype(str), counts, color="steelblue")
    ax.set_title("Facies label distribution", fontweight="bold")
    ax.set_xlabel("Label")
    ax.set_ylabel("Count")
    plt.tight_layout()
    return fig, ax


def plot_confusion_matrices(cm_rf, cm_svm):
    """Plot normalized confusion matrices for Random Forest and SVM."""

    plt.rcParams.update(
        {
            "font.size": 18,
            "axes.titlesize": 24,
            "axes.labelsize": 20,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
        }
    )

    fig, ax = plt.subplots(1, 2, figsize=(16, 7))

    hm1 = sns.heatmap(
        cm_rf,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        linewidths=2,
        linecolor="black",
        cbar=False,
        annot_kws={"size": 16, "weight": "bold"},
        ax=ax[0],
    )
    ax[0].set_title("Random Forest", fontweight="bold")
    ax[0].set_xlabel("Predicted Label", fontweight="bold")
    ax[0].set_ylabel("True Label", fontweight="bold")

    threshold_rf = cm_rf.max() / 2 if cm_rf.size else 0
    for text, value in zip(hm1.texts, cm_rf.flatten()):
        text.set_color("white" if value > threshold_rf else "black")

    hm2 = sns.heatmap(
        cm_svm,
        annot=True,
        fmt=".2f",
        cmap="Greens",
        linewidths=2,
        linecolor="black",
        cbar=False,
        annot_kws={"size": 16, "weight": "bold"},
        ax=ax[1],
    )
    ax[1].set_title("SVM", fontweight="bold")
    ax[1].set_xlabel("Predicted Label", fontweight="bold")
    ax[1].set_ylabel("True Label", fontweight="bold")

    threshold_svm = cm_svm.max() / 2 if cm_svm.size else 0
    for text, value in zip(hm2.texts, cm_svm.flatten()):
        text.set_color("white" if value > threshold_svm else "black")

    plt.tight_layout()
    return fig, ax