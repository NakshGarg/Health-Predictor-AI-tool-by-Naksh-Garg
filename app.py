import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import shap
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go

from data_preprocessing import DataPreprocessor
from model_training import ModelTrainer

# Set page configuration
st.set_page_config(
    page_title="Disease Predictor AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Define paths
MODEL_DIR = "saved_models"
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.joblib")
VISUALIZATIONS_DIR = "visualizations"
MODEL_VISUALIZATIONS_DIR = "model_visualizations"
EXPLANATIONS_DIR = "model_explanations"

# Create directories if they don't exist
for directory in [MODEL_DIR, VISUALIZATIONS_DIR, MODEL_VISUALIZATIONS_DIR, EXPLANATIONS_DIR]:
    if not os.path.exists(directory):
        os.makedirs(directory)

# Load the best model if it exists
@st.cache_resource
def load_best_model():
    if os.path.exists(BEST_MODEL_PATH):
        return joblib.load(BEST_MODEL_PATH)
    return None

# Load the preprocessor
@st.cache_resource
def get_preprocessor():
    return DataPreprocessor()

# Function to make predictions
def predict_disease(model, preprocessor, input_data):
    # Convert input data to DataFrame
    input_df = pd.DataFrame([input_data])
    
    # Preprocess the input data
    input_processed = preprocessor.preprocessor.transform(input_df)
    
    # Make prediction
    prediction = model.predict(input_processed)[0]
    prediction_proba = model.predict_proba(input_processed)[0]
    
    return prediction, prediction_proba

# Function to explain prediction
def explain_prediction(model, preprocessor, input_data):
    # Convert input data to DataFrame
    input_df = pd.DataFrame([input_data])
    
    # Preprocess the input data
    input_processed = preprocessor.preprocessor.transform(input_df)
    
    # Create explainer
    if hasattr(model, 'estimators_'):  # For Random Forest or similar
        explainer = shap.TreeExplainer(model)
    else:
        # For other models, use KernelExplainer with a sample of the data
        background = input_processed  # Using the input itself as background
        explainer = shap.KernelExplainer(model.predict_proba, background)
    
    # Calculate SHAP values
    shap_values = explainer.shap_values(input_processed)
    
    # For models that return a list of SHAP values (one per class), take the positive class
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    
    # Get feature names
    feature_names = preprocessor.get_feature_names()
    
    # Create a DataFrame with feature names and SHAP values
    if len(feature_names) == shap_values.shape[1]:
        shap_df = pd.DataFrame({
            'Feature': feature_names,
            'SHAP Value': shap_values[0]
        })
    else:
        # If feature names don't match, use generic names
        shap_df = pd.DataFrame({
            'Feature': [f'Feature {i}' for i in range(shap_values.shape[1])],
            'SHAP Value': shap_values[0]
        })
    
    # Sort by absolute SHAP value
    shap_df['Abs SHAP Value'] = shap_df['SHAP Value'].abs()
    shap_df = shap_df.sort_values('Abs SHAP Value', ascending=False).drop('Abs SHAP Value', axis=1)
    
    return shap_df

# Main app
def main():
    # Sidebar
    st.sidebar.title("Disease Predictor AI")
    st.sidebar.image("https://img.icons8.com/color/96/000000/heart-health.png", width=100)
    
    # Navigation
    page = st.sidebar.radio("Navigation", ["Home", "Data Exploration", "Prediction", "Model Performance"])
    
    # Initialize preprocessor
    preprocessor = get_preprocessor()
    
    # Load best model
    best_model = load_best_model()
    
    # Home page
    if page == "Home":
        st.title("🏥 Disease Predictor AI")
        st.markdown("""
        ## Welcome to the Disease Predictor AI Dashboard
        
        This application uses machine learning to predict disease risk based on patient health data.
        
        ### Features:
        - **Data Exploration**: Visualize and understand health data patterns
        - **Disease Prediction**: Get real-time predictions with explanations
        - **Model Performance**: View model metrics and performance visualizations
        
        ### How it works:
        1. We collect patient health data (age, vitals, symptoms, lab results)
        2. Our AI models analyze this data to identify risk patterns
        3. The system provides a prediction with an explanation of key risk factors
        
        ### Getting Started:
        Use the navigation panel on the left to explore the different sections of the application.
        """)
        
        # Display sample images if available
        col1, col2 = st.columns(2)
        
        with col1:
            if os.path.exists(os.path.join(VISUALIZATIONS_DIR, "correlation_heatmap.png")):
                st.image(os.path.join(VISUALIZATIONS_DIR, "correlation_heatmap.png"), caption="Sample Correlation Heatmap")
            else:
                st.info("Data visualizations will appear here after data processing.")
        
        with col2:
            if os.path.exists(os.path.join(MODEL_VISUALIZATIONS_DIR, "model_performance_comparison.png")):
                st.image(os.path.join(MODEL_VISUALIZATIONS_DIR, "model_performance_comparison.png"), caption="Model Performance Comparison")
            else:
                st.info("Model performance visualizations will appear here after model training.")
    
    # Data Exploration page
    elif page == "Data Exploration":
        st.title("📊 Data Exploration")
        
        # Upload data
        uploaded_file = st.file_uploader("Upload your health dataset (CSV)", type=["csv"])
        
        if uploaded_file is not None:
            # Load data
            data = pd.read_csv(uploaded_file)
            preprocessor.data = data
            
            # Display basic info
            st.subheader("Dataset Overview")
            st.write(f"Shape: {data.shape}")
            st.write(f"Columns: {', '.join(data.columns)}")
            
            # Display first few rows
            st.subheader("Sample Data")
            st.dataframe(data.head())
            
            # Display summary statistics
            st.subheader("Summary Statistics")
            st.dataframe(data.describe())
            
            # Check for missing values
            st.subheader("Missing Values")
            missing_data = data.isnull().sum()
            missing_percent = (missing_data / len(data)) * 100
            missing_df = pd.DataFrame({
                'Missing Values': missing_data,
                'Percentage': missing_percent
            })
            st.dataframe(missing_df)
            
            # Visualizations
            st.subheader("Data Visualizations")
            
            # Select visualization type
            viz_type = st.selectbox(
                "Select Visualization Type",
                ["Distribution", "Correlation", "Pairplot", "Box Plot"]
            )
            
            if viz_type == "Distribution":
                # Select column for distribution
                column = st.selectbox("Select Column", data.columns)
                
                # Create distribution plot
                fig = px.histogram(data, x=column, marginal="box", title=f"Distribution of {column}")
                st.plotly_chart(fig, use_container_width=True)
                
            elif viz_type == "Correlation":
                # Create correlation heatmap
                numeric_data = data.select_dtypes(include=['float64', 'int64'])
                correlation = numeric_data.corr()
                
                fig = px.imshow(
                    correlation,
                    text_auto=True,
                    aspect="auto",
                    color_continuous_scale="RdBu_r",
                    title="Correlation Heatmap"
                )
                st.plotly_chart(fig, use_container_width=True)
                
            elif viz_type == "Pairplot":
                # Select columns for pairplot
                numeric_cols = data.select_dtypes(include=['float64', 'int64']).columns.tolist()
                selected_cols = st.multiselect(
                    "Select Columns (max 5 recommended)",
                    numeric_cols,
                    default=numeric_cols[:min(3, len(numeric_cols))]
                )
                
                if selected_cols:
                    # Create pairplot with Plotly
                    fig = px.scatter_matrix(
                        data,
                        dimensions=selected_cols,
                        title="Pairplot of Selected Features"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
            elif viz_type == "Box Plot":
                # Select column for box plot
                numeric_cols = data.select_dtypes(include=['float64', 'int64']).columns.tolist()
                column = st.selectbox("Select Column", numeric_cols)
                
                # Select grouping variable (optional)
                categorical_cols = data.select_dtypes(include=['object', 'category']).columns.tolist()
                group_by = st.selectbox(
                    "Group By (optional)",
                    ["None"] + categorical_cols
                )
                
                # Create box plot
                if group_by == "None":
                    fig = px.box(data, y=column, title=f"Box Plot of {column}")
                else:
                    fig = px.box(data, x=group_by, y=column, title=f"Box Plot of {column} by {group_by}")
                
                st.plotly_chart(fig, use_container_width=True)
            
            # Save processed data
            if st.button("Process Data and Save Visualizations"):
                with st.spinner("Processing data and generating visualizations..."):
                    # Explore data
                    eda_results = preprocessor.explore_data()
                    
                    # Visualize data
                    preprocessor.visualize_data(save_dir=VISUALIZATIONS_DIR)
                    
                    st.success("Data processed and visualizations saved successfully!")
    
    # Prediction page
    elif page == "Prediction":
        st.title("🔮 Disease Prediction")
        
        if best_model is None:
            st.warning("No trained model found. Please train a model first.")
        else:
            st.info("Enter patient information to get a disease prediction.")
            
            # Create form for input data
            with st.form("prediction_form"):
                # Create columns for better layout
                col1, col2 = st.columns(2)
                
                # Example input fields (customize based on your dataset)
                with col1:
                    age = st.number_input("Age", min_value=0, max_value=120, value=50)
                    gender = st.selectbox("Gender", ["Male", "Female"])
                    chest_pain = st.selectbox("Chest Pain Type", ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"])
                    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=200, value=120)
                    cholesterol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
                
                with col2:
                    blood_sugar = st.checkbox("Fasting Blood Sugar > 120 mg/dl")
                    ecg_result = st.selectbox("Resting ECG", ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"])
                    max_heart_rate = st.number_input("Maximum Heart Rate", min_value=60, max_value=220, value=150)
                    exercise_angina = st.checkbox("Exercise Induced Angina")
                    st_depression = st.number_input("ST Depression Induced by Exercise", min_value=0.0, max_value=10.0, value=0.0, step=0.1)
                
                # Submit button
                submit_button = st.form_submit_button("Predict")
            
            # Process form submission
            if submit_button:
                # Prepare input data (customize based on your dataset)
                input_data = {
                    'age': age,
                    'gender': gender,
                    'chest_pain_type': chest_pain,
                    'resting_bp': resting_bp,
                    'cholesterol': cholesterol,
                    'fasting_blood_sugar': blood_sugar,
                    'resting_ecg': ecg_result,
                    'max_heart_rate': max_heart_rate,
                    'exercise_angina': exercise_angina,
                    'st_depression': st_depression
                }
                
                # Make prediction
                try:
                    prediction, prediction_proba = predict_disease(best_model, preprocessor, input_data)
                    
                    # Display prediction
                    st.subheader("Prediction Result")
                    
                    # Create columns for prediction and explanation
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Display prediction with gauge chart
                        if len(prediction_proba) == 2:  # Binary classification
                            disease_prob = prediction_proba[1] * 100
                            
                            fig = go.Figure(go.Indicator(
                                mode="gauge+number",
                                value=disease_prob,
                                domain={'x': [0, 1], 'y': [0, 1]},
                                title={'text': "Disease Risk"},
                                gauge={
                                    'axis': {'range': [0, 100]},
                                    'bar': {'color': "darkblue"},
                                    'steps': [
                                        {'range': [0, 30], 'color': "green"},
                                        {'range': [30, 70], 'color': "yellow"},
                                        {'range': [70, 100], 'color': "red"}
                                    ],
                                    'threshold': {
                                        'line': {'color': "red", 'width': 4},
                                        'thickness': 0.75,
                                        'value': disease_prob
                                    }
                                }
                            ))
                            
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Display prediction text
                            if disease_prob > 50:
                                st.error(f"High risk of disease detected ({disease_prob:.1f}%)")
                            else:
                                st.success(f"Low risk of disease detected ({disease_prob:.1f}%)")
                        else:
                            # For multi-class classification
                            st.write(f"Predicted Class: {prediction}")
                            
                            # Create bar chart for class probabilities
                            classes = [f"Class {i}" for i in range(len(prediction_proba))]
                            fig = px.bar(
                                x=classes,
                                y=prediction_proba,
                                title="Prediction Probabilities",
                                labels={"x": "Class", "y": "Probability"}
                            )
                            st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        # Get prediction explanation
                        try:
                            shap_df = explain_prediction(best_model, preprocessor, input_data)
                            
                            st.subheader("Factors Influencing Prediction")
                            
                            # Display top factors
                            fig = px.bar(
                                shap_df.head(10),
                                x="SHAP Value",
                                y="Feature",
                                orientation='h',
                                title="Top 10 Influential Factors",
                                color="SHAP Value",
                                color_continuous_scale=px.colors.diverging.RdBu_r
                            )
                            fig.update_layout(yaxis={'categoryorder': 'total ascending'})
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Interpretation
                            st.subheader("Interpretation")
                            positive_factors = shap_df[shap_df["SHAP Value"] > 0].head(3)
                            negative_factors = shap_df[shap_df["SHAP Value"] < 0].head(3)
                            
                            if not positive_factors.empty:
                                st.write("**Factors increasing disease risk:**")
                                for _, row in positive_factors.iterrows():
                                    st.write(f"- {row['Feature']}: {row['SHAP Value']:.4f}")
                            
                            if not negative_factors.empty:
                                st.write("**Factors decreasing disease risk:**")
                                for _, row in negative_factors.iterrows():
                                    st.write(f"- {row['Feature']}: {row['SHAP Value']:.4f}")
                        
                        except Exception as e:
                            st.warning(f"Could not generate explanation: {str(e)}")
                
                except Exception as e:
                    st.error(f"Error making prediction: {str(e)}")
                    st.info("Make sure the input features match the features used during model training.")
    
    # Model Performance page
    elif page == "Model Performance":
        st.title("📈 Model Performance")
        
        # Check if model visualizations exist
        if os.path.exists(MODEL_VISUALIZATIONS_DIR) and any(os.listdir(MODEL_VISUALIZATIONS_DIR)):
            # Display model performance comparison
            st.subheader("Model Performance Comparison")
            performance_path = os.path.join(MODEL_VISUALIZATIONS_DIR, "model_performance_comparison.png")
            if os.path.exists(performance_path):
                st.image(performance_path)
            
            # Display ROC curves
            st.subheader("ROC Curves")
            roc_path = os.path.join(MODEL_VISUALIZATIONS_DIR, "roc_curves.png")
            if os.path.exists(roc_path):
                st.image(roc_path)
            
            # Display confusion matrices
            st.subheader("Confusion Matrices")
            confusion_matrices = [f for f in os.listdir(MODEL_VISUALIZATIONS_DIR) if f.startswith("confusion_matrix_")]
            
            if confusion_matrices:
                cols = st.columns(min(len(confusion_matrices), 2))
                for i, matrix_file in enumerate(confusion_matrices):
                    col_idx = i % 2
                    with cols[col_idx]:
                        matrix_path = os.path.join(MODEL_VISUALIZATIONS_DIR, matrix_file)
                        st.image(matrix_path, caption=matrix_file.replace("confusion_matrix_", "").replace(".png", "").replace("_", " "))
            
            # Display SHAP explanations
            st.subheader("Feature Importance (SHAP)")
            if os.path.exists(EXPLANATIONS_DIR):
                shap_files = [f for f in os.listdir(EXPLANATIONS_DIR) if f.endswith(".png")]
                
                for shap_file in shap_files:
                    shap_path = os.path.join(EXPLANATIONS_DIR, shap_file)
                    st.image(shap_path, caption=shap_file.replace(".png", "").replace("_", " "))
        else:
            st.info("No model performance visualizations available. Train models first to see performance metrics.")
            
            # Option to train models
            st.subheader("Train Models")
            st.write("Upload a dataset to train models and generate performance visualizations.")
            
            uploaded_file = st.file_uploader("Upload your health dataset (CSV)", type=["csv"])
            
            if uploaded_file is not None:
                # Load data
                data = pd.read_csv(uploaded_file)
                
                # Select target column
                target_column = st.selectbox("Select Target Column", data.columns)
                
                # Train models button
                if st.button("Train Models"):
                    with st.spinner("Training models and generating visualizations..."):
                        try:
                            # Initialize preprocessor
                            preprocessor = DataPreprocessor()
                            preprocessor.data = data
                            
                            # Preprocess data
                            X, y = preprocessor.preprocess_data(target_column=target_column)
                            
                            # Split data
                            X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
                            
                            # Get feature names
                            feature_names = preprocessor.get_feature_names()
                            
                            # Train models
                            trainer = ModelTrainer()
                            results = trainer.train_models(X_train, y_train, X_test, y_test, feature_names)
                            
                            # Visualize results
                            trainer.visualize_results(save_dir=MODEL_VISUALIZATIONS_DIR)
                            
                            # Explain best model
                            explanations = trainer.explain_model(X_test, save_dir=EXPLANATIONS_DIR)
                            
                            # Save models
                            trainer.save_models(save_dir=MODEL_DIR)
                            
                            st.success("Models trained and visualizations generated successfully!")
                            st.info("Refresh the page to view model performance visualizations.")
                        
                        except Exception as e:
                            st.error(f"Error training models: {str(e)}")

# Run the app
if __name__ == "__main__":
    main()