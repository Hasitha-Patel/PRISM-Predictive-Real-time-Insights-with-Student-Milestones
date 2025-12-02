import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import random
import pickle
import os

# --- Common Data Preprocessing Function ---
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

# --- Personalized Message Functions ---
def get_overall_score_message(score):
    if 90 <= score <= 100:
        return "Outstanding Work! Your dedication shines through, leading to excellent predicted math scores. Keep nurturing your strong study habits and passion for learning – you're doing incredibly well!"
    elif 75 <= score < 90:
        return "Great Progress! Your efforts are clearly paying off, resulting in strong predicted math scores. With continued focus, you're on track for even greater achievements. Keep up the good momentum!"
    elif 60 <= score < 75:
        return "Solid Effort! Your predicted math scores indicate a good foundation. There's always room to grow, and focusing on key areas can help you elevate your performance further. Let's explore how!"
    else: # score < 60
        return "Opportunity to Grow. Your predicted math scores suggest some challenges, but every step is a chance to improve! Let's identify the areas where a little extra focus can make a big difference in your learning journey."

def get_attendance_message(rate):
    if rate > 95:
        return "Fantastic Attendance! Your consistent presence in class is a major asset to your learning. It ensures you don't miss key concepts and discussions. Keep showing up, it truly makes a difference!"
    elif 85 <= rate <= 95:
        return "Good Attendance! You're generally present, which is great for staying on top of your studies. Aiming for even higher consistency can further solidify your learning and engagement."
    else: # rate < 85
        return "Boost Your Presence. We've noticed your attendance could be more consistent. Regular class attendance is strongly linked to understanding new material and participating fully. Every class counts – let's work on being there more often!"

def get_study_hours_message(hours):
    if hours > 15:
        return "Dedicated Study Habits! Your significant time commitment to studying outside of class is clearly a major factor in your success. This discipline is invaluable for deep understanding and mastery. Excellent work!"
    elif 8 <= hours <= 15:
        return "Productive Study Time. You're putting in good study hours, which is a solid foundation. Consider exploring effective study techniques or increasing your focus during these hours to maximize your learning efficiency."
    else: # hours < 8
        return "Increase Your Study Focus. A bit more dedicated study time each week could significantly boost your understanding and confidence in math. Even short, focused sessions can add up to big gains. How can we help you find more time?"

def get_sleep_hours_message(hours):
    if 7 <= hours <= 9:
        return "Rest Well, Learn Well! Getting optimal sleep each night is crucial for focus, memory, and problem-solving skills. Your good sleep habits are supporting your cognitive performance. Keep prioritizing rest!"
    elif (6 <= hours < 7) or (9 < hours <= 10):
        return "Mind Your Rest. Your sleep patterns are generally good, but slight adjustments could enhance your daily energy and concentration. Aim for that sweet spot of 7-9 hours to feel your best."
    else: # hours < 6 or hours > 10
        return "Prioritize Your Sleep. Getting too little or too much sleep can impact your ability to focus and retain information. Aiming for a consistent 7-9 hours will significantly boost your mental clarity and learning capacity. Let's discuss strategies for better rest."

def get_internet_access_message(access):
    if access == 1:
        return "Connected & Equipped. Having reliable internet access at home is a great advantage for learning, research, and accessing educational resources. Make the most of these tools to explore concepts beyond the classroom!"
    else: # access == 0
        return "Bridging the Gap. We understand that consistent internet access at home can be a challenge. This can sometimes affect access to online resources and assignments. Please reach out if you need support finding alternative ways to stay connected for your studies."

def get_extracurricular_message(activities):
    if activities >= 2:
        return "Well-Rounded Engagement! Your involvement in extracurricular activities demonstrates excellent time management and broad interests. Balancing these with your studies can enrich your learning experience. Keep finding that healthy balance!"
    elif activities == 1:
        return "Good Engagement! Participating in one activity can be a great way to balance studies. Consider if there are other areas you'd like to explore, or focus on maximizing the benefits of your current activity."
    else: # activities == 0
        return "Explore New Horizons. While studies are primary, engaging in some extracurricular activities can help develop new skills, relieve stress, and boost overall well-being. Consider trying something new that sparks your interest!"

def get_mobile_phone_message(access):
    if access == 1:
        return "Mobile Access: Your mobile access can be a powerful tool for learning. Use it for educational apps, quick research, and staying organized. Just remember to manage distractions to maximize your focus!"
    else: # access == 0
        return "Mobile Access: Limited mobile access might impact some aspects of digital learning. Explore if alternative ways to access online educational content are available for your studies."


if __name__ == "__main__":
    # Load the dataset
    try:
        df_raw = pd.read_csv('simulated_student_performance_telangana.csv')
    except FileNotFoundError:
        print("Error: 'simulated_student_performance_telangana.csv' not found. Please ensure it's in the same directory.")
        exit()

    df = preprocess_data(df_raw)

    # Define Features and Target
    features = [
        'attendance_rate', 'study_hours_per_week', 'sleep_hours_per_day',
        'internet_access', 'extracurricular_activities', 'mobile_phone_access'
    ]
    target = 'Math_Score'

    X = df[features]
    y = df[target]

    model_path = 'random_forest_model_regressor.pkl'
    model = None

    if os.path.exists(model_path):
        try:
            with open(model_path, 'rb') as file:
                model = pickle.load(file)
            print(f"Loaded trained model from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}. Training a new model.")
            # Fallback to training if loading fails
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            model.fit(X_train, y_train)
            print("Trained a new RandomForestRegressor model.")
    else:
        print(f"Model file '{model_path}' not found. Training a new model.")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        print("Trained a new RandomForestRegressor model.")
        # Optional: Save the newly trained model for future use
        try:
            with open(model_path, 'wb') as file:
                pickle.dump(model, file)
            print(f"Saved newly trained model to {model_path}")
        except Exception as e:
            print(f"Could not save model: {e}")


    # Make Predictions
    df['Predicted_Math_Score'] = model.predict(X).round(0)

    # --- Generate and Display Graphs ---
    print("\n--- Generating Performance Graphs ---")

    # 1. Actual vs. Predicted Scores Scatter Plot
    plt.figure(figsize=(8, 7))
    sns.scatterplot(x=df['Math_Score'], y=df['Predicted_Math_Score'], alpha=0.6, color='#1f77b4')
    plt.plot([df['Math_Score'].min(), df['Math_Score'].max()],
             [df['Math_Score'].min(), df['Math_Score'].max()],
             linestyle='--', color='gray', linewidth=1.5, label='Perfect Prediction')
    plt.title('Actual vs. Predicted Math Scores', fontsize=14)
    plt.xlabel('Actual Score', fontsize=12)
    plt.ylabel('Predicted Score', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig('actual_vs_predicted_scores.png')
    plt.close() # Close plot to free memory

    # 2. Distribution of Scores (Actual vs. Predicted)
    plt.figure(figsize=(8, 6))
    sns.histplot(df['Math_Score'], kde=True, color='#2ca02c', label='Actual Scores', alpha=0.6, stat='density', linewidth=0)
    sns.histplot(df['Predicted_Math_Score'], kde=True, color='#d62728', label='Predicted Scores', alpha=0.6, stat='density', linewidth=0)
    plt.title('Distribution of Math Scores (Actual vs. Predicted)', fontsize=14)
    plt.xlabel('Score', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.legend()
    plt.tight_layout()
    plt.savefig('score_distribution.png')
    plt.close() # Close plot

    print("Graphs 'actual_vs_predicted_scores.png' and 'score_distribution.png' saved.")

    # --- Showcase Personalized Feedback for a few sample students ---
    print("\n--- Personalized Feedback for Sample Students ---")
    num_students_df = len(df)
    sample_student_ids = random.sample(range(1, num_students_df + 1), 5)
    for student_id in sample_student_ids:
        student = df[df['Student_ID'] == student_id].iloc[0]
        print(f"\n--- Feedback for Student ID: {int(student['Student_ID'])} ---")
        print(f"  Actual Grade: {student['performance_grade']}, Assigned Score: {int(student['Math_Score'])}, Predicted Score: {int(student['Predicted_Math_Score'])}")
        print(f"  Attendance Rate: {student['attendance_rate']}%")
        print(f"  Study Hours/Week: {student['study_hours_per_week']}")
        print(f"  Sleep Hours/Day: {student['sleep_hours_per_day']}")
        print(f"  Internet Access: {'Yes' if student['internet_access'] == 1 else 'No'}")
        print(f"  Extracurricular Activities: {int(student['extracurricular_activities'])}")
        print(f"  Mobile Phone Access: {'Yes' if student['mobile_phone_access'] == 1 else 'No'}")

        print("\n  Overall Performance:")
        print(f"  - {get_overall_score_message(student['Predicted_Math_Score'])}")

        print("\n  Key Contributing Factors:")
        print(f"  - Attendance: {get_attendance_message(student['attendance_rate'])}")
        print(f"  - Study: {get_study_hours_message(student['study_hours_per_week'])}")
        print(f"  - Sleep: {get_sleep_hours_message(student['sleep_hours_per_day'])}")
        print(f"  - Internet Access: {get_internet_access_message(student['internet_access'])}")
        print(f"  - Extracurriculars: {get_extracurricular_message(student['extracurricular_activities'])}")
        print(f"  - Mobile Phone: {get_mobile_phone_message(student['mobile_phone_access'])}")
        print("-" * 50)