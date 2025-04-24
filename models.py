# models.py - Contains model training and classification functions

import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from utils import preprocess_email, mask_pii

# Define email categories
EMAIL_CATEGORIES = ["Billing Issues", "Technical Support", "Account Management", 
                   "Information Request", "Feedback", "Complaint", "Incident"]

class EmailClassifier:
    def __init__(self, model_type="transformer"):
        """
        Initialize the email classifier.
        
        Args:
            model_type: Type of model to use ("transformer" or "traditional")
        """
        self.model_type = model_type
        self.model = None
        self.vectorizer = None
        self.classes = None
        
        # Set model paths
        self.model_dir = "models"
        os.makedirs(self.model_dir, exist_ok=True)
        self.model_path = os.path.join(self.model_dir, f"email_classifier_{model_type}.pkl")
        self.vectorizer_path = os.path.join(self.model_dir, "tfidf_vectorizer.pkl")
        
        # Check if model exists, load if it does
        if os.path.exists(self.model_path) and (model_type == "traditional" and os.path.exists(self.vectorizer_path)):
            self.load_model()
        else:
            if model_type == "transformer":
                # Use pre-trained transformer model
                self.tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    "distilbert-base-uncased", 
                    num_labels=len(EMAIL_CATEGORIES)
                )
                self.classes = EMAIL_CATEGORIES
            else:
                # Will be initialized during training
                self.model = None
                self.vectorizer = None
                self.classes = None
    
    def train(self, data_path):
        """
        Train the email classifier on the provided dataset.
        
        Args:
            data_path: Path to the CSV file containing email data
        """
        # Load data
        df = pd.read_csv(data_path)
        
        # Split into features and target
        X = df['email'].values
        y = df['type'].values
        
        # Keep track of classes
        self.classes = np.unique(y)
        
        # Mask PII in training data
        X_masked = []
        for email in X:
            masked_email, _ = mask_pii(email)
            X_masked.append(masked_email)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_masked, y, test_size=0.2, random_state=42
        )
        
        if self.model_type == "transformer":
            # Fine-tune the transformer model
            from transformers import TrainingArguments, Trainer
            from datasets import Dataset
            
            # Prepare dataset
            train_dataset = Dataset.from_dict({
                "text": X_train,
                "label": [self.classes.tolist().index(label) for label in y_train]
            })
            
            test_dataset = Dataset.from_dict({
                "text": X_test,
                "label": [self.classes.tolist().index(label) for label in y_test]
            })
            
            # Define training arguments
            training_args = TrainingArguments(
                output_dir="./results",
                num_train_epochs=3,
                per_device_train_batch_size=8,
                per_device_eval_batch_size=8,
                warmup_steps=500,
                weight_decay=0.01,
                logging_dir="./logs",
            )
            
            # Create trainer
            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=test_dataset
            )
            
            # Train model
            trainer.train()
            
            # Save model
            self.model.save_pretrained(self.model_path)
            self.tokenizer.save_pretrained(os.path.join(self.model_dir, "tokenizer"))
            
        else:
            # Train traditional ML model with TF-IDF
            self.vectorizer = TfidfVectorizer(max_features=5000)
            X_train_tfidf = self.vectorizer.fit_transform(X_train)
            X_test_tfidf = self.vectorizer.transform(X_test)
            
            # Train Random Forest model
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
            self.model.fit(X_train_tfidf, y_train)
            
            # Evaluate model
            y_pred = self.model.predict(X_test_tfidf)
            print(classification_report(y_test, y_pred))
            
            # Save model and vectorizer
            joblib.dump(self.model, self.model_path)
            joblib.dump(self.vectorizer, self.vectorizer_path)
    
    def load_model(self):
        """Load the trained model from disk"""
        if self.model_type == "transformer":
            from transformers import pipeline
            
            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(os.path.join(self.model_dir, "tokenizer"))
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
            self.classes = EMAIL_CATEGORIES
        else:
            # Load traditional model and vectorizer
            self.model = joblib.load(self.model_path)
            self.vectorizer = joblib.load(self.vectorizer_path)
            self.classes = self.model.classes_
    
    def predict(self, email_text):
        """
        Predict the category of an email.
        
        Args:
            email_text: The email text to classify
            
        Returns:
            The predicted category
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded. Call train() or load_model() first.")
        
        if self.model_type == "transformer":
            # Create classification pipeline
            classifier = pipeline(
                "text-classification", 
                model=self.model, 
                tokenizer=self.tokenizer,
                return_all_scores=True
            )
            
            # Get prediction
            result = classifier(email_text)
            
            # Get highest scoring class
            top_score_idx = np.argmax([score["score"] for score in result[0]])
            return self.classes[top_score_idx]
        else:
            # Preprocess email and vectorize
            processed_email = preprocess_email(email_text)
            email_vector = self.vectorizer.transform([processed_email])
            
            # Predict
            return self.model.predict(email_vector)[0]

# Create a global instance with default parameters
classifier = EmailClassifier(model_type="traditional")

def train_model(data_path):
    """
    Train the email classifier model on the provided dataset.
    
    Args:
        data_path: Path to CSV file with email data
    """
    global classifier
    classifier.train(data_path)
    
def predict_category(email_text):
    """
    Predict the category of an email.
    
    Args:
        email_text: The email text to classify
        
    Returns:
        The predicted category
    """
    global classifier
    
    # If model is not loaded, use default prediction
    if classifier.model is None:
        # For demonstration purposes, predict based on keywords
        email_lower = email_text.lower()
        
        if "incident" in email_lower or "crash" in email_lower or "error" in email_lower:
            return "Incident"
        elif "bill" in email_lower or "payment" in email_lower or "charge" in email_lower:
            return "Billing Issues"
        elif "account" in email_lower or "password" in email_lower or "login" in email_lower:
            return "Account Management"
        elif "help" in email_lower or "support" in email_lower or "fix" in email_lower:
            return "Technical Support"
        else:
            return "Information Request"
    
    # Use trained model for prediction
    return classifier.predict(email_text)
    
def initialize_model():
    """Initialize the model for first-time use"""
    # This is a placeholder for when you have your training data ready
    # In a production environment, you'd call:
    # train_model("path/to/your/email_dataset.csv")
    pass

# Initialize model when module is imported
initialize_model()