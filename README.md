## README

This python package was designed for geological facies classification on the F3 seismic benchmark dataset.

## Project Description

This project reproduces the F3 facies classification benchmark using traditional machine learning methods (Random forest and Support Vector Machine (SVM)) on 3D seismic data.

## Seismic Section Exploration

We begin with exploring the seismic dataset to understand its structure, visualize the data, and analyze the facies distribution:

![Seismic Section](docs/images/seismic_cut.png)

Inline slices (constant x-coordinate) and crossline slices (constant y-coordinate), and time/depth slices (constant z-coordinate) of seismic data with marked facies.

## Visualization of the results and models' performance

After training our machine learning models, we evaluate and visualize their performances and compare it to the original paper by Alaudah et al. (2019).

![Confusion Matrix](docs/images/confusion_matrix.png)

Confusion Matrixes for the traines models.

## Structure

- `seismic_facies/data.py` - loading and preparing the F3 dataset
- `seismic_facies/features.py` - feature extraction (statistical, texture, geometric)
- `seismic_facies/models.py` - Random Forest and SVM models
- `seismic_facies/evaluation.py` - confusion matrix and metrics
- `seismic_facies/visualization.py` - plotting seismic slices and results

## Install

```bash
pip install -e .
```

## References

Alaudah et al. (2019). A machine-learning benchmark for facies classification.
You can read it here: https://arxiv.org/abs/1901.07659

## Authors

Name: Sveta Abdykdayrova
Matriculation number: 473814

## Thanks

Thanks to Anil Yildiz and V Mithlesh Kumar for learning opportunity, industry-specific lectures and practical exercises.
Thanks to Dennis Zimmer for providing local server for free.