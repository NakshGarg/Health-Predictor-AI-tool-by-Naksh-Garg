import os
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
import matplotlib.pyplot as plt

from data_preprocessing import DataPreprocessor
from model_training import ModelTrainer

# Create directories if they don't exist
for directory in ["data", "visualizations", "model_visualizations", "model_explanations", "saved_models"]:
    if not os.path.exists(directory):
        os.makedirs(directory)

def generate_sample_dataset():
    """
    Generate a sample health dataset for demonstration purposes.
    Uses the breast cancer dataset from scikit-learn and adds some synthetic features.
    
    Returns:
    --------
    str
        Path to the generated CSV file
    """
    print("Generating sample health dataset...")
    
    # Load breast cancer dataset
    cancer = load_breast_cancer()
    
    # Create DataFrame
    data = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    
    # Add target column (1 = malignant, 0 = benign)
    data['disease'] = cancer.target
    
    # Add some synthetic features
    np.random.seed(42)
    
    # Age (synthetic)
    data['age'] = np.random.normal(50, 15, size=len(data)).astype(int)
    data['age'] = np.clip(data['age'], 20, 90)  # Clip to reasonable range
    
    # Gender (synthetic)
    data['gender'] = np.random.choice(['Male', 'Female'], size=len(data))
    
    # Blood pressure (synthetic)
    data['systolic_bp'] = np.random.normal(120, 15, size=len(data)).astype(int)
    data['diastolic_bp'] = np.random.normal(80, 10, size=len(data)).astype(int)
    
    # Cholesterol (synthetic)
    data['cholesterol'] = np.random.normal(200, 40, size=len(data)).astype(int)
    
    # Blood sugar (synthetic)
    data['blood_sugar'] = np.random.normal(100, 25, size=len(data)).astype(int)
    
    # Smoking status (synthetic)
    data['smoking'] = np.random.choice(['Never', 'Former', 'Current'], size=len(data))
    
    # Exercise level (synthetic)
    data['exercise'] = np.random.choice(['Low', 'Moderate', 'High'], size=len(data))
    
    # Save to CSV
    data_path = os.path.join("data", "health_data.csv")
    data.to_csv(data_path, index=False)
    
    print(f"Sample dataset generated and saved to {data_path}")
    print(f"Dataset shape: {data.shape}")
    print(f"Features: {', '.join(data.columns)}")
    
    return data_path

def run_pipeline(data_path=None):
    """
    Run the complete disease prediction pipeline.
    
    Parameters:
    -----------
    data_path : str, optional
        Path to the dataset. If None, a sample dataset will be generated.
        
    Returns:
    --------
    None
    """
    # Generate sample dataset if not provided
    if data_path is None:
        data_path = generate_sample_dataset()
    
    print("\n" + "="*50)
    print("DISEASE PREDICTION PIPELINE")
    print("="*50)
    
    # Step 1: Data Preprocessing
    print("\nStep 1: Data Preprocessing")
    print("-"*30)
    
    preprocessor = DataPreprocessor(data_path)
    data = preprocessor.load_data()
    
    # Explore data
    print("\nExploring data...")
    eda_results = preprocessor.explore_data()
    
    # Visualize data
    print("\nGenerating data visualizations...")
    preprocessor.visualize_data(save_dir="visualizations")
    
    # Preprocess data
    print("\nPreprocessing data...")
    X, y = preprocessor.preprocess_data(target_column="disease")
    
    # Split data
    print("\nSplitting data into train and test sets...")
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
    
    # Get feature names
    feature_names = preprocessor.get_feature_names()
    
    # Step 2: Model Training
    print("\nStep 2: Model Training")
    print("-"*30)
    
    trainer = ModelTrainer()
    
    print("\nTraining multiple models...")
    results = trainer.train_models(X_train, y_train, X_test, y_test, feature_names)
    
    # Visualize results
    print("\nGenerating model performance visualizations...")
    trainer.visualize_results(save_dir="model_visualizations")
    
    # Step 3: Model Explainability
    print("\nStep 3: Model Explainability")
    print("-"*30)
    
    print("\nGenerating model explanations with SHAP...")
    explanations = trainer.explain_model(X_test, save_dir="model_explanations")
    
    # Step 4: Save Models
    print("\nStep 4: Save Models")
    print("-"*30)
    
    print("\nSaving trained models...")
    trainer.save_models(save_dir="saved_models")
    
    print("\n" + "="*50)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("="*50)
    
    print("\nNext Steps:")
    print("1. Run the Streamlit dashboard with: streamlit run app.py")
    print("2. Use the dashboard to explore data, make predictions, and view model performance")
    print("3. Customize the models and features for your specific use case")

if __name__ == "__main__":
    run_pipeline()