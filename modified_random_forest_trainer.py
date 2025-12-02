import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import pickle

# Load dataset
df = pd.read_csv(r'C:\Users\Hasitha_09\Desktop\2Student_Performace_Prediction\updated_simulated_student_performance_with_grades.csv')


# Define feature columns and target column (adjust these based on your CSV headers)
feature_columns = [
    'attendance_rate', 
    'study_hours_per_week', 
    'sleep_hours_per_day',
    'internet_access', 
    'extracurricular_activities', 
    'mobile_phone_access'
]
target_column = 'performance_score'  # Replace with your actual target column name

# Convert categorical Yes/No fields to numeric
df['internet_access'] = df['internet_access'].map({'Yes': 1, 'No': 0})
df['mobile_phone_access'] = df['mobile_phone_access'].map({'Yes': 1, 'No': 0})

# Separate features (X) and target (y)
X = df[feature_columns]
y = df[target_column]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train random forest regressor model
model = RandomForestRegressor(n_estimators=200, max_depth=None, random_state=42)
model.fit(X_train_scaled, y_train)

# Save scaler and model
pickle.dump(scaler, open('scaler.pkl', 'wb'))
pickle.dump(model, open('random_forest_model_regressor.pkl', 'wb'))

print("Training completed and files saved: scaler.pkl, random_forest_model_regressor.pkl")

