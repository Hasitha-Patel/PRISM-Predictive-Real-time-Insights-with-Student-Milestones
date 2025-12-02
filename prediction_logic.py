import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
import base64
# --- Common Data Preprocessing Function ---
def preprocess_single_student_input(student_data):
    df = pd.DataFrame([student_data])
    binary_cols = ['internet_access', 'mobile_phone_access']
    for col in binary_cols:
        df[col] = df[col].map({'Yes': 1, 'No': 0})
    df[binary_cols] = df[binary_cols].fillna(0)
    required_features = [
        'attendance_rate', 'study_hours_per_week', 'sleep_hours_per_day',
        'internet_access', 'extracurricular_activities', 'mobile_phone_access'
    ]
    inputs = df[required_features].values
    return inputs
# --- Feedback and suggestion functions ---
def get_overall_score_message_crispy(score):
    if 90 <= score <= 100:
        return "Excellent! Top performance."
    elif 75 <= score < 90:
        return "Strong performance. Keep going."
    elif 60 <= score < 75:
        return "Good foundation. Room to grow."
    else:
        return "Growth opportunity. Focus needed."
def get_attendance_message_crispy(rate):
    if rate > 95:
        return "Superb attendance!"
    elif 85 <= rate <= 95:
        return "Consistent attendance. Good."
    else:
        return "Boost attendance for learning."
def get_study_hours_message_crispy(hours):
    if hours > 15:
        return "Highly dedicated study!"
    elif 8 <= hours <= 15:
        return "Good study routine."
    else:
        return "Increase study focus."
def get_sleep_hours_message_crispy(hours):
    if 7 <= hours <= 9:
        return "Optimal sleep, sharp mind."
    elif (6 <= hours < 7) or (9 < hours <= 10):
        return "Better rest for focus."
    else:
        return "Prioritize sleep for learning."
def get_internet_access_message_crispy(access):
    return "Connected. Access resources." if access == 1 else "Limited access. Seek support."
def get_extracurricular_message_crispy(activities):
    if activities >= 2:
        return "Well-rounded. Great balance!"
    elif activities == 1:
        return "Good engagement."
    else:
        return "Explore new activities."
def get_mobile_phone_message_crispy(access):
    return "Mobile access. Utilize wisely." if access == 1 else "Limited mobile access."
def get_suggestions(student_data, predicted_score):
    suggestions = {}
    if predicted_score < 70:
        if student_data['attendance_rate'] < 85:
            suggestions['Attendance'] = "Aim for 90%+ attendance. Regular presence enhances understanding."
        if student_data['study_hours_per_week'] < 8:
            suggestions['Study Hours'] = "Dedicate 8-10 hours/week to focused study sessions."
        if not (7 <= student_data['sleep_hours_per_day'] <= 9):
            suggestions['Sleep'] = "Ensure 7-9 hours of quality sleep for better concentration."
    if student_data['internet_access'] == 'No':
        suggestions['Internet Access'] = "Explore community centers or school resources for internet access."
    if student_data['mobile_phone_access'] == 'No':
        suggestions['Mobile Phone Access'] = "Consider using school resources or public libraries."
    if student_data['extracurricular_activities'] == 0:
        suggestions['Extracurriculars'] = "Engage in 1-2 activities to boost well-being and skills."
    if predicted_score >= 90:
        suggestions['Excellence'] = "Maintain excellent habits. Consider advanced topics or peer mentoring."
    elif 75 <= predicted_score < 90:
        suggestions['Next Steps'] = "Review challenging concepts regularly. Seek advanced problems."
    elif 60 <= predicted_score < 75:
        suggestions['Focus Areas'] = "Identify weak topics. Practice regularly, seek help."
    else:
        suggestions['Urgent Support'] = "Connect with teachers/tutors immediately. Focus on basics."
    if not suggestions:
        suggestions['Message'] = "Everything is good. Keep it up!"
    return suggestions
# --- Plotting Functions ---
def create_student_vs_class_line(student_data, class_averages, parameters, labels):
    student_y = [student_data[param] for param in parameters]
    class_y = [class_averages[param] for param in parameters]
    x = np.arange(len(parameters))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, student_y, marker='o', color='green', label='Student')
    ax.plot(x, class_y, marker='o', color='orange', label='Class Avg')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('Value')
    ax.set_title('Parameter Comparison')
    ax.legend()
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    return f"data:image/png;base64,{img_base64}"
def create_scatter_all_students(prediction_records):
    fig, ax = plt.subplots(figsize=(8,6))
    colors = []
    xs, ys = [], []
    for rec in prediction_records:
        xs.append(rec.study_hours_per_week)
        ys.append(rec.predicted_score)
        if rec.predicted_score >= 80:
            colors.append('green')
        elif rec.predicted_score >= 60:
            colors.append('yellow')
        else:
            colors.append('red')
    ax.scatter(xs, ys, c=colors, alpha=0.7)
    ax.set_xlabel('Study Hours per Week')
    ax.set_ylabel('Predicted Score')
    ax.set_title('Study Hours vs. Predicted Score')
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    return f"data:image/png;base64,{img_base64}"
def get_prediction_and_feedback(model, student_input_data, all_predictions=None, class_averages=None, labels=None):
    processed_input = preprocess_single_student_input(student_input_data)
    predicted_score = model.predict(processed_input)[0].round(0)
    feedback = {
        'overall': get_overall_score_message_crispy(predicted_score),
        'attendance': get_attendance_message_crispy(student_input_data['attendance_rate']),
        'study': get_study_hours_message_crispy(student_input_data['study_hours_per_week']),
        'sleep': get_sleep_hours_message_crispy(student_input_data['sleep_hours_per_day']),
        'internet_access': get_internet_access_message_crispy(1 if student_input_data['internet_access']=='Yes' else 0),
        'extracurriculars': get_extracurricular_message_crispy(student_input_data['extracurricular_activities']),
        'mobile_phone': get_mobile_phone_message_crispy(1 if student_input_data['mobile_phone_access']=='Yes' else 0)
    }
    suggestions = get_suggestions(student_input_data, predicted_score)
    student_line_chart = None
    scatter_chart = None
    if class_averages and labels:
        student_line_chart = create_student_vs_class_line(student_input_data, class_averages, list(class_averages.keys()), labels)
    if all_predictions:
        scatter_chart = create_scatter_all_students(all_predictions)
    return predicted_score, feedback, suggestions, student_line_chart, scatter_chart