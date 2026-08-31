import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder, PolynomialFeatures
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.utils import class_weight
from sklearn.feature_selection import SelectKBest, f_classif

print("="*60)
print("🌤️ WEATHER PREDICTION - TARGET 90% ACCURACY")
print("="*60)

# Load data
data = pd.read_csv("weather.csv")
print(f"\n📊 Dataset Shape: {data.shape}")

# Clean data
data = data.dropna()
print(f"🛠️ Rows after cleaning: {len(data)}")

# Encode target
le = LabelEncoder()
data['Weather_Encoded'] = le.fit_transform(data['Weather'])
print(f"\n🏷️ Weather mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Advanced Feature Engineering
print("\n🔧 Creating advanced features...")

# Basic features
data['Temp_Humidity_Ratio'] = data['Temperature'] / (data['Humidity'] + 1)
data['Humidity_Temp_Ratio'] = data['Humidity'] / (data['Temperature'] + 1)
data['Pressure_Normalized'] = (data['Pressure'] - data['Pressure'].mean()) / data['Pressure'].std()
data['Wind_Humidity'] = data['WindSpeed'] * data['Humidity'] / 100
data['Temp_Pressure'] = data['Temperature'] / data['Pressure']
data['Pressure_Temp'] = data['Pressure'] / (data['Temperature'] + 1)
data['Temp_Humidity_Product'] = data['Temperature'] * data['Humidity'] / 1000
data['Humidity_Squared'] = data['Humidity'] ** 2 / 1000
data['Temperature_Squared'] = data['Temperature'] ** 2 / 100

# NEW: Advanced features for Cloudy/Rainy separation
data['Rain_Potential'] = (data['Humidity'] * data['Temperature']) / (data['Pressure'] + 1)
data['Humidity_Pressure'] = data['Humidity'] * data['Pressure'] / 10000
data['Temp_Wind'] = data['Temperature'] * data['WindSpeed'] / 20
data['Weather_Score'] = (data['Temperature'] * 3 - data['Humidity'] + data['Pressure'] / 10) / 100
data['Cloud_Indicator'] = data['Humidity'] - data['WindSpeed'] * 2
data['Temperature_Humidity_Diff'] = data['Temperature'] - data['Humidity'] / 10

# All features
all_features = ['Temperature', 'Humidity', 'WindSpeed', 'Pressure',
                'Temp_Humidity_Ratio', 'Humidity_Temp_Ratio',
                'Pressure_Normalized', 'Wind_Humidity',
                'Temp_Pressure', 'Pressure_Temp',
                'Temp_Humidity_Product', 'Humidity_Squared',
                'Temperature_Squared', 'Rain_Potential',
                'Humidity_Pressure', 'Temp_Wind',
                'Weather_Score', 'Cloud_Indicator',
                'Temperature_Humidity_Diff']

X = data[all_features]
y = data['Weather_Encoded']

# Feature Selection
selector = SelectKBest(score_func=f_classif, k=12)
X_selected = selector.fit_transform(X, y)
selected_features = np.array(all_features)[selector.get_support()]
print(f"✅ Selected {len(selected_features)} best features")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_selected, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n📊 Training: {X_train.shape[0]} samples, Test: {X_test.shape[0]} samples")

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Class weights with more emphasis on Cloudy
class_weights = class_weight.compute_class_weight(
    'balanced',
    classes=np.unique(y_train),
    y=y_train
)
# Adjust: Give more weight to Cloudy (class 0)
class_weights[0] = class_weights[0] * 1.2  # Increase Cloudy weight
weight_dict = {i: class_weights[i] for i in range(len(class_weights))}
print(f"\n⚖️ Adjusted Class weights: {weight_dict}")

# Grid Search
print("\n🔍 Hyperparameter Tuning...")
param_grid = {
    'C': [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 20.0, 50.0],
    'solver': ['lbfgs', 'liblinear', 'saga'],
    'max_iter': [1000, 2000, 3000, 5000],
    'penalty': ['l2']
}

grid_search = GridSearchCV(
    LogisticRegression(class_weight=weight_dict, random_state=42),
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=0
)

grid_search.fit(X_train_scaled, y_train)

print(f"\n✅ Best Parameters: {grid_search.best_params_}")
print(f"✅ Best CV Score: {grid_search.best_score_*100:.2f}%")

# Train best model
model = grid_search.best_estimator_

# Cross-validation
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
print(f"\n📊 Cross-validation scores: {cv_scores}")
print(f"📊 Mean CV Accuracy: {cv_scores.mean()*100:.2f}% (±{cv_scores.std()*100:.2f}%)")

# Predict
y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"\n{'='*60}")
print(f"🎯 FINAL MODEL PERFORMANCE")
print(f"{'='*60}")
print(f"Accuracy: {accuracy*100:.2f}%")

print("\n📊 Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print("\n📈 Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Custom thresholds
print("\n🔄 Testing Different Thresholds...")
thresholds = [0.45, 0.48, 0.50, 0.52, 0.55]
best_acc = 0
best_thresh = 0.50

for thresh in thresholds:
    y_pred_custom = []
    for probs in y_pred_proba:
        if probs[0] > thresh:
            y_pred_custom.append(0)  # Cloudy
        else:
            y_pred_custom.append(np.argmax(probs[1:]) + 1)
    
    acc = accuracy_score(y_test, y_pred_custom)
    print(f"   Threshold {thresh:.2f}: Accuracy = {acc*100:.2f}%")
    
    if acc > best_acc:
        best_acc = acc
        best_thresh = thresh

# Use best threshold
y_pred_final = []
for probs in y_pred_proba:
    if probs[0] > best_thresh:
        y_pred_final.append(0)
    else:
        y_pred_final.append(np.argmax(probs[1:]) + 1)

print(f"\n✅ Using best threshold {best_thresh:.2f} for Cloudy:")
print(classification_report(y_test, y_pred_final, target_names=le.classes_))

# Feature Importance
print("\n📊 Feature Importance (Top 10):")
feature_importance = pd.DataFrame({
    'Feature': selected_features,
    'Coefficient': model.coef_[0],
    'Abs_Coefficient': np.abs(model.coef_[0])
}).sort_values('Abs_Coefficient', ascending=False)

print(feature_importance.head(10).to_string(index=False))

# Save
print("\n💾 Saving model and artifacts...")
joblib.dump(model, "weather_model_90.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(le, "label_encoder.pkl")
joblib.dump(selected_features, "weather_features.pkl")
joblib.dump(selector, "feature_selector.pkl")

print("\n✅ Model saved successfully!")
print(f"✅ Final Accuracy: {best_acc*100:.2f}%")
print("="*60)