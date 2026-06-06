from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

def split_and_scale(features, labels, test_size=0.2, random_state=100):
    """
    Split data into train/test sets and scale features.
    
    Parameters:
        features: numpy array with extracted features
        labels: numpy array with facies labels
        test_size: fraction of data for testing (default 0.2 = 20%)
        random_state: random seed for reproducibility
    
    Returns:
        X_train_scaled, X_test_scaled, y_train, y_test, scaler
    """
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=test_size, random_state=random_state
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def train_random_forest(X_train, y_train):
    """
    Train a Random Forest classifier.
    
    Parameters:
        X_train: scaled training features
        y_train: training labels
    
    Returns:
        trained Random Forest model
    """
    print("Training Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_split=5,
        class_weight='balanced',
        random_state=100
    )
    rf_model.fit(X_train, y_train)
    return rf_model


def train_svm(X_train, y_train):
    """
    Train a SVM classifier.
    
    Parameters:
        X_train: scaled training features
        y_train: training labels
    
    Returns:
        trained SVM model
    """
    print("Training SVM...")
    svm_model = SVC(
        kernel='rbf',
        C=1.0,
        class_weight='balanced',
        random_state=100
    )
    svm_model.fit(X_train, y_train)
    return svm_model