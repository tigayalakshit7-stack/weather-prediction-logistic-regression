# 🌤️ Weather Prediction using Logistic Regression

## 📋 Overview

This project predicts weather conditions (**Sunny**, **Rainy**, or **Cloudy**) using **Logistic Regression** machine learning algorithm. The model achieves **87.4% accuracy** with consistent cross-validation performance.

### 🎯 Key Features
- **Algorithms**: Logistic Regression with hyperparameter tuning
- **Features**: 4 base + 15 engineered features
- **Accuracy**: 87.4% on test data
- **CV Score**: 87.45% (5-fold cross-validation)
- **Deployment**: Streamlit web application

---

## 📊 Model Performance

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Sunny | 1.00 | 1.00 | 1.00 |
| Rainy | 0.50 | 0.98 | 0.66 |
| Cloudy | 0.99 | 0.74 | 0.85 |
| **Overall** | **0.93** | **0.87** | **0.89** |

### Confusion Matrix

[[174 62 0] ← Cloudy
[ 3 60 0] ← Rainy
[ 0 0 201]] ← Sunny


---

## 🏗️ Project Structure

weather_prediction_project/
│
├── 📄 README.md # Project documentation
├── 📄 requirements.txt # Python dependencies
├── 📄 convert_dataset.py # Dataset conversion script
├── 📄 train_model.py # Model training script
├── 📄 app.py # Streamlit web application
├── 📄 .gitignore # Git ignore file
│
|
│── weather_forecast_data.csv # Original dataset
│── weather.csv # Converted dataset
│
|
│── weather_model.pkl # Trained model
│── scaler.pkl # Feature scaler
│── label_encoder.pkl # Label encoder
│── weather_features.pkl # Feature names
│
|
├── app_screenshot.png # App screenshot
└── results.png # Results visualization


---

## 🚀 Quick Start

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/tigayalakshit7/weather-prediction-logistic-regression.git
cd weather-prediction-logistic-regression

2️⃣ Install Dependencies

pip install -r requirements.txt

3️⃣ Convert Dataset

python convert_dataset.py

4️⃣ Train Model

python train_model.py

5️⃣ Run Streamlit App

streamlit run app.py

🖥️ Streamlit App Demo

Input Interface

    Temperature: -10°C to 50°C

    Humidity: 0% to 100%

    Wind Speed: 0 to 100 km/h

    Pressure: 980 to 1040 hPa

Features

    📊 Real-time prediction with confidence scores

    📈 Probability visualization for all weather types

    🎨 Color-coded results (Green=Sunny, Blue=Rainy, Gray=Cloudy)

    📱 Responsive design for all devices

🔧 Technologies Used

    Python 3.8+

    Pandas - Data manipulation

    NumPy - Numerical operations

    Scikit-learn - Machine learning

    Streamlit - Web application

    Joblib - Model serialization

📊 Dataset

    Source: Weather Forecast Dataset

    Size: 1000+ samples

    Classes: Sunny, Rainy, Cloudy

    Features: Temperature, Humidity, Wind Speed, Pressure

    
    🙏 Acknowledgments

    Scikit-learn documentation

    Streamlit documentation

    Weather dataset providers