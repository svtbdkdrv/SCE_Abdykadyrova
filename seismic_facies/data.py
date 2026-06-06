import numpy as np

def load_data(path):
    """
    Load seismic data from a .npy file.
    
    Parameters:
        path: path to the .npy file
    
    Returns:
        numpy array with seismic data
    """
    data = np.load(path)
    return data


def load_labels(path):
    """
    Load facies labels from a .npy file.
    
    Parameters:
        path: path to the .npy file
    
    Returns:
        numpy array with labels
    """
    labels = np.load(path)
    return labels