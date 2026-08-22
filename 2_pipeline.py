import pandas as pd
import matplotlib.pyplot as plt

# 1. Load Data
df = pd.read_csv('student_data.csv')
print("Initial Data Shape:", df.shape)

# 2. Data Cleaning
# Fill missing values using the median to avoid skewing data
df['study_hours'] = df['study_hours'].fillna(df['study_hours'].median())
df['sleep_hours'] = df['sleep_hours'].fillna(df['sleep_hours'].median())
print("\nMissing values after cleaning:\n", df.isnull().sum())

# 3. Exploratory Data Analysis (EDA) & Visualization
plt.figure(figsize=(10, 6))
plt.scatter(df['study_hours'], df['expected_score'], alpha=0.6, color='blue')
plt.title('Impact of Study Hours on Expected Score')
plt.xlabel('Study Hours')
plt.ylabel('Expected Score')
plt.grid(True)
plt.savefig('eda_plot.png')
print("\nEDA plot saved as eda_plot.png")