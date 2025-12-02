import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error # Regression metrics

# Import Regressor Models
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression, Ridge, Lasso # Use Linear models for regression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor # For XGBoost Regression


# --- Common Data Preprocessing Function (copied for self-containment) ---
def preprocess_data(df_input):
    df = df_input.copy()

    binary_cols = ['internet_access', 'extracurricular_activities', 'mobile_phone_access']
    for col in binary_cols:
        df[col] = df[col].map({'Yes': 1, 'No': 0})

    grade_to_score_map = {
        'Fail': 45, 'D': 60, 'C': 75, 'B': 85, 'A': 95
    }
    df['Math_Score'] = df['performance_grade'].map(grade_to_score_map)

    if 'Student_ID' not in df.columns:
        df['Student_ID'] = range(1, len(df) + 1)

    return df

# Function to print regression metrics
def print_metrics(y_test, y_pred, model_name):
    print(f"\n--- {model_name} Metrics ---")
    print(f"R2 Score: {r2_score(y_test, y_pred):.3f}")
    print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, y_pred):.3f}")
    print(f"Root Mean Squared Error (RMSE): {np.sqrt(mean_squared_error(y_test, y_pred)):.3f}")

if __name__ == "__main__":
    # Load dataset
    try:
        df_raw = pd.read_csv("simulated_student_performance_telangana.csv")
    except FileNotFoundError:
        print("Error: 'simulated_student_performance_telangana.csv' not found. Ensure it's in the same directory.")
        exit()

    df = preprocess_data(df_raw)

    # Features and target
    features = [
        'attendance_rate', 'study_hours_per_week', 'sleep_hours_per_day',
        'internet_access', 'extracurricular_activities', 'mobile_phone_access'
    ]
    target = 'Math_Score'

    X = df[features]
    y = df[target]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ---------------------- LINEAR REGRESSION ----------------------
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    y_pred_lr = lr.predict(X_test_scaled)
    print_metrics(y_test, y_pred_lr, "Linear Regression")

    # ---------------------- K-NEIGHBORS REGRESSOR ----------------------
    knn = KNeighborsRegressor()
    param_grid = {"n_neighbors": [3, 5, 7]}
    grid_knn = GridSearchCV(knn, param_grid, cv=5, scoring='r2', n_jobs=-1)
    grid_knn.fit(X_train_scaled, y_train)
    y_pred_knn = grid_knn.best_estimator_.predict(X_test_scaled)
    print("K-Neighbors Regressor Best Params:", grid_knn.best_params_)
    print_metrics(y_test, y_pred_knn, "K-Neighbors Regressor")

    # ---------------------- SUPPORT VECTOR REGRESSOR (SVR) ----------------------
    # SVR can be computationally intensive, using a small subset of parameters
    svr = SVR()
    param_grid = {"C": [0.1, 1], "kernel": ["rbf"]} # Reduced search space for demo
    grid_svr = GridSearchCV(svr, param_grid, cv=3, scoring='r2', n_jobs=-1) # Reduced CV for faster demo
    grid_svr.fit(X_train_scaled, y_train)
    y_pred_svr = grid_svr.best_estimator_.predict(X_test_scaled)
    print("SVR Best Params:", grid_svr.best_params_)
    print_metrics(y_test, y_pred_svr, "Support Vector Regressor (SVR)")

    # ---------------------- DECISION TREE REGRESSOR ----------------------
    dt = DecisionTreeRegressor(random_state=42)
    param_grid = {"max_depth": [3, 5, 10, None]}
    grid_dt = GridSearchCV(dt, param_grid, cv=5, scoring='r2', n_jobs=-1)
    grid_dt.fit(X_train, y_train) # Tree models don't always need scaling
    y_pred_dt = grid_dt.best_estimator_.predict(X_test)
    print("Decision Tree Regressor Best Params:", grid_dt.best_params_)
    print_metrics(y_test, y_pred_dt, "Decision Tree Regressor")

    # ---------------------- RANDOM FOREST REGRESSOR ----------------------
    rf = RandomForestRegressor(random_state=42)
    param_grid = {"n_estimators": [50, 100, 200], "max_depth": [10, None]}
    grid_rf = GridSearchCV(rf, param_grid, cv=5, scoring='r2', n_jobs=-1)
    grid_rf.fit(X_train, y_train) # Tree models don't always need scaling
    y_pred_rf = grid_rf.best_estimator_.predict(X_test)
    print("Random Forest Regressor Best Params:", grid_rf.best_params_)
    print_metrics(y_test, y_pred_rf, "Random Forest Regressor")

    # ---------------------- XGBOOST REGRESSOR ----------------------
    xgb = XGBRegressor(random_state=42, n_jobs=-1)
    param_grid = {"n_estimators": [50, 100], "max_depth": [3, 5]} # Reduced search space
    grid_xgb = GridSearchCV(xgb, param_grid, cv=5, scoring='r2', n_jobs=-1)
    grid_xgb.fit(X_train, y_train) # XGBoost can handle unscaled data too
    y_pred_xgb = grid_xgb.best_estimator_.predict(X_test)
    print("XGBoost Regressor Best Params:", grid_xgb.best_params_)
    print_metrics(y_test, y_pred_xgb, "XGBoost Regressor")