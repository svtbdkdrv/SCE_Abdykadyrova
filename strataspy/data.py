import numpy as np
import os

## you can choose what size dataset you would like to download:
    # load_seismic(size="small")
    # load_seismic(size="medium")
    # load_seismic(size="large")

def load_seismic(size="medium", data_path="data_subsets/"):
    """
    Load seismic data and labels.
    
    Parameters:
        size: "small", "medium", or "large"
        data_path: path to the data_subsets folder
    
    Returns:
        seismic: numpy array with seismic data
        labels: numpy array with facies labels
    """
    seismic_path = os.path.join(data_path, size, "seismic.npy")
    labels_path = os.path.join(data_path, size, "labels.npy")
    
    seismic = np.load(seismic_path)
    labels = np.load(labels_path)
    
    print(f"Loaded {size} dataset: {seismic.shape}")
    
    return seismic, labels