import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import os

class DataPreprocessor:
    def __init__(self, data_path=None):
        """
        Initialize the DataPreprocessor with a path to the dataset.
        
        Parameters:
        -----------
        data_path : str
            Path to the CSV file containing health data
        """
        self.data_path = data_path
        self.data = None
        self.X = None
        self.y = None
        self.numerical_features = None
        self.categorical_features = None
        self.preprocessor = None
        
    def load_data(self, data_path=None):
        """
        Load the dataset from the specified path.
        
        Parameters:
        -----------
        data_path : str, optional
            Path to the CSV file containing health data
            
        Returns:
        --------
        pandas.DataFrame
            The loaded dataset
        """
        if data_path is not None:
            self.data_path = data_path
            
        if self.data_path is None:
            raise ValueError("Data path not specified")
            
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found at {self.data_path}")
            
        self.data = pd.read_csv(self.data_path)
        print(f"Data loaded successfully with shape: {self.data.shape}")
        return self.data
    
    def explore_data(self):
        """
        Perform basic exploratory data analysis on the dataset.
        
        Returns:
        --------
        dict
            Dictionary containing EDA results
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
            
        eda_results = {}
        
        # Basic info
        eda_results['shape'] = self.data.shape
        eda_results['columns'] = self.data.columns.tolist()
        eda_results['dtypes'] = self.data.dtypes
        eda_results['missing_values'] = self.data.isnull().sum()
        eda_results['missing_percentage'] = (self.data.isnull().sum() / len(self.data)) * 100
        
        # Summary statistics
        eda_results['summary_stats'] = self.data.describe()
        
        return eda_results
    
    def visualize_data(self, save_dir=None):
        """
        Create visualizations for the dataset.
        
        Parameters:
        -----------
        save_dir : str, optional
            Directory to save the visualizations
            
        Returns:
        --------
        None
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
            
        if save_dir is not None and not os.path.exists(save_dir):
            os.makedirs(save_dir)
            
        # Distribution of target variable
        if 'disease' in self.data.columns:
            plt.figure(figsize=(10, 6))
            sns.countplot(x='disease', data=self.data)
            plt.title('Distribution of Disease')
            plt.xlabel('Disease')
            plt.ylabel('Count')
            if save_dir:
                plt.savefig(os.path.join(save_dir, 'disease_distribution.png'))
            plt.close()
            
        # Correlation heatmap
        plt.figure(figsize=(12, 10))
        numeric_data = self.data.select_dtypes(include=['float64', 'int64'])
        correlation = numeric_data.corr()
        sns.heatmap(correlation, annot=True, cmap='coolwarm', linewidths=0.5)
        plt.title('Correlation Heatmap')
        if save_dir:
            plt.savefig(os.path.join(save_dir, 'correlation_heatmap.png'))
        plt.close()
        
        # Pairplot for key features
        if len(numeric_data.columns) > 1:
            if 'disease' in self.data.columns:
                sns.pairplot(self.data, hue='disease', vars=numeric_data.columns[:5])
            else:
                sns.pairplot(self.data, vars=numeric_data.columns[:5])
            plt.suptitle('Pairplot of Key Features', y=1.02)
            if save_dir:
                plt.savefig(os.path.join(save_dir, 'pairplot.png'))
            plt.close()
    
    def preprocess_data(self, target_column='disease'):
        """
        Preprocess the data by handling missing values, encoding categorical variables,
        and scaling numerical features.
        
        Parameters:
        -----------
        target_column : str
            Name of the target column
            
        Returns:
        --------
        tuple
            Preprocessed features (X) and target variable (y)
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
            
        # Separate features and target
        if target_column not in self.data.columns:
            raise ValueError(f"Target column '{target_column}' not found in the dataset")
            
        self.y = self.data[target_column]
        self.X = self.data.drop(target_column, axis=1)
        
        # Identify numerical and categorical features
        self.numerical_features = self.X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        self.categorical_features = self.X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        print(f"Numerical features: {self.numerical_features}")
        print(f"Categorical features: {self.categorical_features}")
        
        # Create preprocessing pipelines
        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        # Combine preprocessing steps
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, self.numerical_features),
                ('cat', categorical_transformer, self.categorical_features)
            ])
        
        # Apply preprocessing
        X_processed = self.preprocessor.fit_transform(self.X)
        
        print(f"Preprocessing complete. X shape: {X_processed.shape}")
        
        return X_processed, self.y
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """
        Split the data into training and testing sets.
        
        Parameters:
        -----------
        X : array-like
            Features
        y : array-like
            Target variable
        test_size : float
            Proportion of the dataset to include in the test split
        random_state : int
            Random seed for reproducibility
            
        Returns:
        --------
        tuple
            X_train, X_test, y_train, y_test
        """
        from sklearn.model_selection import train_test_split
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y if len(np.unique(y)) > 1 else None
        )
        
        print(f"Data split complete. Training set size: {X_train.shape}, Test set size: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def get_feature_names(self):
        """
        Get the feature names after preprocessing.
        
        Returns:
        --------
        list
            List of feature names after preprocessing
        """
        if self.preprocessor is None:
            raise ValueError("Preprocessor not created. Call preprocess_data() first.")
            
        # Get feature names from the preprocessor
        feature_names = []
        
        # Get numerical feature names (these remain the same)
        if self.numerical_features:
            feature_names.extend(self.numerical_features)
            
        # Get one-hot encoded feature names
        if self.categorical_features:
            ohe = self.preprocessor.named_transformers_['cat'].named_steps['onehot']
            cat_feature_names = ohe.get_feature_names_out(self.categorical_features)
            feature_names.extend(cat_feature_names)
            
        return feature_names

if __name__ == "__main__":
    # Example usage
    preprocessor = DataPreprocessor("health_data.csv")
    data = preprocessor.load_data()
    
    # Explore data
    eda_results = preprocessor.explore_data()
    print("EDA Results:")
    for key, value in eda_results.items():
        print(f"{key}:")
        print(value)
        print("-" * 50)
    
    # Visualize data
    preprocessor.visualize_data(save_dir="visualizations")
    
    # Preprocess data
    X, y = preprocessor.preprocess_data(target_column="disease")
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)