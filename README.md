## README

This python package was designed for geological facies classification on the F3 seismic benchmark dataset.

## Project Description

This project reproduces the F3 facies classification benchmark using traditional machine learning methods (Random forest and Support Vector Machine (SVM)) on 3D seismic data.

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