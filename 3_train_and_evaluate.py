import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load cleaned data
df = pd.read_csv('student_data.csv')
df['study_hours'] = df['study_hours'].fillna(df['study_hours'].median())
df['sleep_hours'] = df['sleep_hours'].fillna(df['sleep_hours'].median())

# 2. Define Features (X) and Target (y)
X = df[['study_hours', 'attendance_pct', 'previous_marks', 'assignments_completed', 'sleep_hours']]
y = df['expected_score']

# 3. Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Model Training
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Model Evaluation on Test Set
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("=" * 35)
print("     MODEL EVALUATION REPORT       ")
print("=" * 35)
print(f"Mean Absolute Error (MAE)   : {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score (Goodness of Fit)  : {r2:.4f}")
print("=" * 35)

# 6. Visualization: Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, color='darkorange', alpha=0.7, edgecolors='k')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel('Actual Score')
plt.ylabel('Predicted Score')
plt.title('Actual vs. Predicted Student Scores')
plt.grid(True)
plt.tight_layout()
plt.savefig('actual_vs_predicted.png')
print("Evaluation plot saved as 'actual_vs_predicted.png'")