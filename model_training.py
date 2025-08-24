import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
import xgboost as xgb
import joblib
import os
import shap
import time

class ModelTrainer:
    def __init__(self):
        """
        Initialize the ModelTrainer class.
        """
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_names = None
        
    def train_models(self, X_train, y_train, X_test, y_test, feature_names=None):
        """
        Train multiple machine learning models and evaluate their performance.
        
        Parameters:
        -----------
        X_train : array-like
            Training features
        y_train : array-like
            Training target
        X_test : array-like
            Testing features
        y_test : array-like
            Testing target
        feature_names : list, optional
            List of feature names
            
        Returns:
        --------
        dict
            Dictionary containing model evaluation results
        """
        self.feature_names = feature_names
        
        # Define models to train
        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'XGBoost': xgb.XGBClassifier(n_estimators=100, random_state=42),
            'Neural Network': MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
        }
        
        # Train and evaluate each model
        for name, model in models.items():
            print(f"Training {name}...")
            start_time = time.time()
            
            # Train the model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # For models that support probability predictions
            if hasattr(model, "predict_proba"):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            else:
                y_pred_proba = y_pred
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')
            
            # Calculate ROC AUC if applicable (binary classification)
            if len(np.unique(y_test)) == 2:
                roc_auc = roc_auc_score(y_test, y_pred_proba)
            else:
                roc_auc = None
            
            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            
            # Training time
            training_time = time.time() - start_time
            
            # Store model and results
            self.models[name] = model
            self.results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'roc_auc': roc_auc,
                'confusion_matrix': cm,
                'training_time': training_time,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba,
                'y_true': y_test
            }
            
            print(f"{name} - Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
            if roc_auc is not None:
                print(f"{name} - ROC AUC: {roc_auc:.4f}")
            print(f"{name} - Training Time: {training_time:.2f} seconds")
            print("-" * 50)
        
        # Determine the best model based on F1 score
        best_f1 = 0
        for name, results in self.results.items():
            if results['f1'] > best_f1:
                best_f1 = results['f1']
                self.best_model_name = name
                self.best_model = self.models[name]
        
        print(f"Best model: {self.best_model_name} with F1 score: {best_f1:.4f}")
        
        return self.results
    
    def visualize_results(self, save_dir=None):
        """
        Visualize model evaluation results.
        
        Parameters:
        -----------
        save_dir : str, optional
            Directory to save the visualizations
            
        Returns:
        --------
        None
        """
        if not self.results:
            raise ValueError("No model results available. Train models first.")
            
        if save_dir is not None and not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # Comparison of model performance metrics
        metrics = ['accuracy', 'precision', 'recall', 'f1']
        if self.results[list(self.results.keys())[0]]['roc_auc'] is not None:
            metrics.append('roc_auc')
        
        # Create a DataFrame for easy plotting
        performance_df = pd.DataFrame({
            metric: [self.results[model][metric] for model in self.results]
            for metric in metrics
        }, index=self.results.keys())
        
        # Plot performance comparison
        plt.figure(figsize=(12, 8))
        performance_df.plot(kind='bar', figsize=(12, 8))
        plt.title('Model Performance Comparison')
        plt.xlabel('Model')
        plt.ylabel('Score')
        plt.xticks(rotation=45)
        plt.legend(loc='lower right')
        plt.tight_layout()
        if save_dir:
            plt.savefig(os.path.join(save_dir, 'model_performance_comparison.png'))
        plt.close()
        
        # Plot confusion matrices
        for name, results in self.results.items():
            plt.figure(figsize=(8, 6))
            sns.heatmap(
                results['confusion_matrix'],
                annot=True,
                fmt='d',
                cmap='Blues',
                cbar=False
            )
            plt.title(f'Confusion Matrix - {name}')
            plt.xlabel('Predicted Label')
            plt.ylabel('True Label')
            if save_dir:
                plt.savefig(os.path.join(save_dir, f'confusion_matrix_{name.replace(" ", "_")}.png'))
            plt.close()
        
        # Plot ROC curves if applicable (binary classification)
        if self.results[list(self.results.keys())[0]]['roc_auc'] is not None:
            plt.figure(figsize=(10, 8))
            for name, results in self.results.items():
                # Get true labels and predicted probabilities from results
                y_true = results.get('y_true', None)
                y_pred_proba = results.get('y_pred_proba', None)
                
                if y_true is not None and y_pred_proba is not None:
                    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
                    plt.plot(fpr, tpr, label=f'{name} (AUC = {results["roc_auc"]:.4f})')
            
            plt.plot([0, 1], [0, 1], 'k--')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curves')
            plt.legend(loc='lower right')
            if save_dir:
                plt.savefig(os.path.join(save_dir, 'roc_curves.png'))
            plt.close()
    
    def explain_model(self, X_test, save_dir=None):
        """
        Generate model explanations using SHAP.
        
        Parameters:
        -----------
        X_test : array-like
            Test features to explain
        save_dir : str, optional
            Directory to save the explanations
            
        Returns:
        --------
        dict
            Dictionary containing SHAP values and explanations
        """
        if self.best_model is None:
            raise ValueError("No best model available. Train models first.")
            
        if save_dir is not None and not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # Initialize explainer based on model type
        if self.best_model_name in ['Random Forest', 'XGBoost']:
            explainer = shap.TreeExplainer(self.best_model)
        else:
            # For other models, use KernelExplainer with a sample of the data
            # (KernelExplainer can be slow for large datasets)
            sample_size = min(100, X_test.shape[0])
            sample_indices = np.random.choice(X_test.shape[0], sample_size, replace=False)
            background = X_test[sample_indices]
            explainer = shap.KernelExplainer(self.best_model.predict_proba, background)
        
        # Calculate SHAP values
        print(f"Calculating SHAP values for {self.best_model_name}...")
        shap_values = explainer.shap_values(X_test)
        
        # For models that return a list of SHAP values (one per class), take the positive class
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        # Generate and save summary plot
        plt.figure(figsize=(12, 8))
        if self.feature_names is not None:
            shap.summary_plot(shap_values, X_test, feature_names=self.feature_names, show=False)
        else:
            shap.summary_plot(shap_values, X_test, show=False)
        plt.title(f'SHAP Summary Plot - {self.best_model_name}')
        if save_dir:
            plt.savefig(os.path.join(save_dir, 'shap_summary_plot.png'))
        plt.close()
        
        # Generate and save bar plot of feature importance
        plt.figure(figsize=(12, 8))
        if self.feature_names is not None:
            shap.summary_plot(shap_values, X_test, feature_names=self.feature_names, plot_type='bar', show=False)
        else:
            shap.summary_plot(shap_values, X_test, plot_type='bar', show=False)
        plt.title(f'SHAP Feature Importance - {self.best_model_name}')
        if save_dir:
            plt.savefig(os.path.join(save_dir, 'shap_feature_importance.png'))
        plt.close()
        
        return {
            'shap_values': shap_values,
            'explainer': explainer
        }
    
    def save_models(self, save_dir):
        """
        Save trained models to disk.
        
        Parameters:
        -----------
        save_dir : str
            Directory to save the models
            
        Returns:
        --------
        None
        """
        if not self.models:
            raise ValueError("No models available to save. Train models first.")
            
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # Save all models
        for name, model in self.models.items():
            model_path = os.path.join(save_dir, f"{name.replace(' ', '_').lower()}.joblib")
            joblib.dump(model, model_path)
            print(f"Model '{name}' saved to {model_path}")
        
        # Save best model separately
        if self.best_model is not None:
            best_model_path = os.path.join(save_dir, "best_model.joblib")
            joblib.dump(self.best_model, best_model_path)
            
            # Save best model name
            with open(os.path.join(save_dir, "best_model_name.txt"), "w") as f:
                f.write(self.best_model_name)
                
            print(f"Best model '{self.best_model_name}' saved to {best_model_path}")
    
    @staticmethod
    def load_model(model_path):
        """
        Load a trained model from disk.
        
        Parameters:
        -----------
        model_path : str
            Path to the saved model
            
        Returns:
        --------
        object
            Loaded model
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")
            
        model = joblib.load(model_path)
        print(f"Model loaded from {model_path}")
        return model

if __name__ == "__main__":
    # Example usage (assuming X_train, X_test, y_train, y_test are available)
    from data_preprocessing import DataPreprocessor
    
    # Load and preprocess data
    preprocessor = DataPreprocessor("health_data.csv")
    data = preprocessor.load_data()
    X, y = preprocessor.preprocess_data()
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
    feature_names = preprocessor.get_feature_names()
    
    # Train models
    trainer = ModelTrainer()
    results = trainer.train_models(X_train, X_test, y_train, y_test, feature_names)
    
    # Visualize results
    trainer.visualize_results(save_dir="model_visualizations")
    
    # Explain best model
    explanations = trainer.explain_model(X_test, save_dir="model_explanations")
    
    # Save models
    trainer.save_models(save_dir="saved_models")