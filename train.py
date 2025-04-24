# train.py - Script to train the email classification model

import pandas as pd
import sys
import os
from models import EmailClassifier

def load_data(file_path):
    """
    Load email data from CSV file
    
    Args:
        file_path: Path to CSV file
        
    Returns:
        Pandas DataFrame with emails and categories
    """
    # Check if file exists
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.")
        sys.exit(1)
        
    # Try to load the file
    try:
        df = pd.read_csv(file_path)
        
        # Verify required columns
        required_cols = ['email', 'type']
        if not all(col in df.columns for col in required_cols):
            print(f"Error: CSV file must contain columns: {required_cols}")
            sys.exit(1)
            
        return df
    except Exception as e:
        print(f"Error loading data: {str(e)}")
        sys.exit(1)

def train_model(data_path, model_type="traditional"):
    """
    Train the email classification model
    
    Args:
        data_path: Path to CSV file with email data
        model_type: Type of model to train ("transformer" or "traditional")
    """
    print(f"Loading data from {data_path}...")
    df = load_data(data_path)
    
    print(f"Training {model_type} model on {len(df)} emails...")
    classifier = EmailClassifier(model_type=model_type)
    classifier.train(data_path)
    
    print("Model training complete!")
    print(f"Model saved to: models/email_classifier_{model_type}.pkl")

if __name__ == "__main__":
    # Parse command line arguments
    if len(sys.argv) < 2:
        print("Usage: python train.py <data_path> [model_type]")
        print("model_type can be 'transformer' or 'traditional' (default: traditional)")
        sys.exit(1)
        
    data_path = sys.argv[1]
    model_type = sys.argv[2] if len(sys.argv) > 2 else "traditional"
    
    if model_type not in ["transformer", "traditional"]:
        print("Error: model_type must be 'transformer' or 'traditional'")
        sys.exit(1)
        
    # Train the model
    train_model(data_path, model_type)