# app/data_loader.py
import pandas as pd
import kagglehub
from kagglehub import KaggleDatasetAdapter

# Global variable to store the dataset
_dataset = None

def load_dataset(dataset_name, file_name):
    """
    Load dataset from Kaggle using the Kaggle API
    
    Parameters:
    dataset_name (str): Name of the Kaggle dataset (e.g., "username/dataset-name")
    file_name (str): Name of the CSV file to load
    
    Returns:
    pandas.DataFrame: Loaded dataset
    """
    global _dataset
    
    _dataset = kagglehub.dataset_load(
    KaggleDatasetAdapter.PANDAS,
    "khusheekapoor/vehicle-insurance-fraud-detection",
    "carclaims.csv",
)
    
    return _dataset

def get_dataset():
    """
    Get the loaded dataset
    
    Returns:
    pandas.DataFrame: The dataset
    """
    global _dataset
    if _dataset is None:
        raise ValueError("Dataset not loaded. Call load_dataset() first.")
    return _dataset

def set_dataset(dataset):
    """
    Set the dataset (useful for testing or alternative loading methods)
    
    Parameters:
    dataset (pandas.DataFrame): Dataset to set
    """
    global _dataset
    _dataset = dataset