import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Generate 500 student records
n_students = 500
data = {
    'study_hours': np.random.uniform(1, 10, n_students),
    'attendance_pct': np.random.uniform(60, 100, n_students),
    'previous_marks': np.random.uniform(40, 100, n_students),
    'assignments_completed': np.random.randint(0, 10, n_students),
    'sleep_hours': np.random.uniform(4, 9, n_students)
}

df = pd.DataFrame(data)

# Create a realistic target score based on inputs, adding some random noise
df['expected_score'] = (
    (df['study_hours'] * 3) +
    (df['attendance_pct'] * 0.3) +
    (df['previous_marks'] * 0.3) +
    (df['assignments_completed'] * 2) +
    (df['sleep_hours'] * 1.5) +
    np.random.normal(0, 5, n_students) 
)

# Cap scores at a realistic 100 maximum
df['expected_score'] = df['expected_score'].clip(0, 100)

# Inject intentional missing values to demonstrate data cleaning later
df.loc[10:15, 'study_hours'] = np.nan
df.loc[50:55, 'sleep_hours'] = np.nan

df.to_csv('student_data.csv', index=False)
print("student_data.csv generated successfully!")