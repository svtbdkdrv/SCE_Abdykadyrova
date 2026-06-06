import matplotlib.pyplot as plt
import seaborn as sns


def plot_confusion_matrices(cm_rf, cm_svm):
    """
    Plot confusion matrices for Random Forest and SVM side by side.
    
    Parameters:
        cm_rf: confusion matrix for Random Forest (from get_confusion_matrix)
        cm_svm: confusion matrix for SVM (from get_confusion_matrix)
    """
    plt.rcParams.update({
        "font.size": 21,
        "axes.titlesize": 28,
        "axes.labelsize": 24,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20
    })

    fig, ax = plt.subplots(1, 2, figsize=(16, 8))

    # Random Forest
    hm1 = sns.heatmap(
        cm_rf, annot=True, fmt=".2f", cmap="Blues",
        linewidths=3, linecolor="black", cbar=False,
        annot_kws={"size": 22, "weight": "bold"}, ax=ax[0]
    )
    ax[0].set_title("Random Forest (Normalized)", fontweight="bold")
    ax[0].set_xlabel("Predicted Label", fontweight="bold")
    ax[0].set_ylabel("True Label", fontweight="bold")

    threshold_rf = cm_rf.max() / 2
    for text, val in zip(hm1.texts, cm_rf.flatten()):
        text.set_color("white" if val > threshold_rf else "black")

    # SVM
    hm2 = sns.heatmap(
        cm_svm, annot=True, fmt=".2f", cmap="Greens",
        linewidths=3, linecolor="black", cbar=False,
        annot_kws={"size": 22, "weight": "bold"}, ax=ax[1]
    )
    ax[1].set_title("SVM (Normalized)", fontweight="bold")
    ax[1].set_xlabel("Predicted Label", fontweight="bold")
    ax[1].set_ylabel("True Label", fontweight="bold")

    threshold_svm = cm_svm.max() / 2
    for text, val in zip(hm2.texts, cm_svm.flatten()):
        text.set_color("white" if val > threshold_svm else "black")

    plt.tight_layout()
    plt.show()