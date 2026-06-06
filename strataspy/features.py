import numpy as np
## I will use code from the project I already did

# Implementing patch extraction, feature engineering, model training, and evaluation

def extract_patches(seismic, labels, patch_size=25, stride=25, max_patches=None):
    
    half = patch_size // 2
    seismic_padded = np.pad(seismic, pad_width=half, mode='reflect') # adding padding to avoid losing edged

    patches = []
    patch_labels = []
    
    #It's a 3D scanner that goes through the seismic cube with 'stride' steps 
    for i in range(0, seismic.shape[0], stride):
            for j in range(0, seismic.shape[1], stride):
                for k in range(0, seismic.shape[2], stride):
                    #checking labels at each position (i, j, k) in the original seismic cube (not in the padded one) to see if it's valid for patch extraction
                    label = labels[i, j, k]
                    
                    # Now we look only for not-empty labels (not equal to 0) to extract patches only around valid labeled pixels
                    if label != 0:
                        p = seismic_padded[i : i + patch_size, # we cut a patch of padded seismic data around the position (i, j, k)
                                        j : j + patch_size, 
                                        k : k + patch_size]
                        patches.append(p) # we add the extracted patch to the list of patches
                        patch_labels.append(label) # we add the corresponding label to the list of patch labels
    patches = np.array(patches) # creating numpy arrays from lists of patches
    patch_labels = np.array(patch_labels) # creating numpy arrays from lists of patch labels
    
    print(f"Extracted patches: {patches.shape}")
    print(f"Extracted patch labels: {patch_labels.shape}")
    
    return patches, patch_labels
