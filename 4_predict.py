import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# Load dataset and train model directly
df = pd.read_csv('student_data.csv')
df['study_hours'] = df['study_hours'].fillna(df['study_hours'].median())
df['sleep_hours'] = df['sleep_hours'].fillna(df['sleep_hours'].median())

X = df[['study_hours', 'attendance_pct', 'previous_marks', 'assignments_completed', 'sleep_hours']]
y = df['expected_score']

model = LinearRegression()
model.fit(X, y)

def categorize_performance(score):
    if score >= 85:
        return "Distinction (Grade A)"
    elif score >= 70:
        return "First Class (Grade B)"
    elif score >= 50:
        return "Average / Pass (Grade C)"
    else:
        return "Needs Improvement (Grade D/F)"

print("\n--- Student Performance Predictor CLI ---")
try:
    study_hrs = float(input("Study Hours per day (1-10): "))
    attendance = float(input("Attendance Percentage (0-100): "))
    prev_marks = float(input("Previous Marks (0-100): "))
    assignments = int(input("Assignments Completed (0-10): "))
    sleep_hrs = float(input("Sleep Hours per day (4-10): "))

    input_data = np.array([[study_hrs, attendance, prev_marks, assignments, sleep_hrs]])
    raw_prediction = model.predict(input_data)[0]
    final_score = min(max(round(raw_prediction, 2), 0), 100)
    category = categorize_performance(final_score)

    print("\n" + "=" * 35)
    print(f" Predicted Score : {final_score} / 100")
    print(f" Classification  : {category}")
    print("=" * 35 + "\n")

except ValueError:
    print("\n[Error] Please provide valid numerical inputs.")