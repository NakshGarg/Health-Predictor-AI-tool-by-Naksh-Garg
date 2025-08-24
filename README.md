# HealthInsight-AI: Disease Prediction System

![HealthInsight-AI](https://img.shields.io/badge/HealthInsight--AI-v1.0-blue)
![Python](https://img.shields.io/badge/Python-3.8%2B-brightgreen)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 🏥 Overview

HealthInsight-AI is an intelligent disease prediction system that leverages machine learning and artificial intelligence to analyze patient health data and predict disease risks with explanations. The system combines data science techniques with explainable AI to provide transparent and interpretable predictions that can help healthcare professionals make informed decisions.

## ✨ Key Features

- **Comprehensive Data Analysis**: Process and analyze health data including demographics, vitals, symptoms, and lab results
- **Multiple ML Models**: Train and compare various models (Logistic Regression, Random Forest, XGBoost, Neural Networks)
- **Explainable Predictions**: Understand why predictions are made using SHAP (SHapley Additive exPlanations)
- **Interactive Dashboard**: User-friendly Streamlit interface for data exploration and real-time predictions
- **Performance Metrics**: Detailed model evaluation with accuracy, precision, recall, F1-score, and ROC-AUC

## 🛠️ Technology Stack

- **Python**: Core programming language
- **Pandas & NumPy**: Data manipulation and numerical operations
- **Scikit-learn**: Machine learning algorithms and preprocessing
- **XGBoost**: Gradient boosting framework
- **TensorFlow/Keras**: Neural network implementation
- **SHAP**: Model explainability
- **Matplotlib & Seaborn**: Data visualization
- **Streamlit**: Interactive web dashboard
- **Plotly**: Interactive plots

## 📋 Project Structure

```
HealthInsight-AI/
├── data/                      # Data directory
│   └── health_data.csv        # Sample health dataset
├── visualizations/            # Data visualization outputs
├── model_visualizations/      # Model performance visualizations
├── model_explanations/        # SHAP explanation visualizations
├── saved_models/              # Trained model files
├── data_preprocessing.py      # Data preprocessing module
├── model_training.py          # Model training and evaluation module
├── app.py                     # Streamlit dashboard
├── main.py                    # Main pipeline script
└── requirements.txt           # Project dependencies
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. Clone the repository:
   ```
   git clone https://github.com/yourusername/HealthInsight-AI.git
   cd HealthInsight-AI
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

### Running the Application

1. Run the main pipeline to process data and train models:
   ```
   python main.py
   ```

2. Launch the Streamlit dashboard:
   ```
   streamlit run app.py
   ```

3. Access the dashboard at http://localhost:8501 in your web browser

## 📊 Usage

### Data Exploration

Upload your health dataset in the "Data Exploration" section to:
- View basic dataset information
- Analyze distributions and correlations
- Generate visualizations for better understanding

### Disease Prediction

Enter patient information in the "Prediction" section to:
- Get real-time disease risk predictions
- View key factors influencing the prediction
- Understand which health indicators contribute most to the risk

### Model Performance

Explore model metrics in the "Model Performance" section to:
- Compare different machine learning models
- View ROC curves and confusion matrices
- Understand feature importance across models

## 🔍 How It Works

1. **Data Preprocessing**: The system cleans, transforms, and normalizes health data
2. **Feature Engineering**: Important features are extracted and prepared for modeling
3. **Model Training**: Multiple ML models are trained and evaluated
4. **Model Selection**: The best-performing model is selected based on metrics
5. **Explainability**: SHAP values explain which factors influence predictions
6. **Prediction**: New patient data is processed and evaluated for disease risk

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgements

- Scikit-learn team for machine learning tools
- SHAP developers for explainability framework
- Streamlit team for the interactive dashboard framework

---

*This project was created with the goal of combining Python, Data Science, ML & AI to save lives with explainable predictions.*