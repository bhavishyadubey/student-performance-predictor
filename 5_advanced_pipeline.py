import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# Load Data
df = pd.read_csv('student_data.csv')
df.fillna(df.median(), inplace=True)

X = df.drop('expected_score', axis=1)
y = df['expected_score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build a Professional Pipeline: Scaling -> Model
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', RandomForestRegressor(random_state=42))
])

# Hyperparameter Tuning (Grid Search)
param_grid = {
    'model__n_estimators': [50, 100],
    'model__max_depth': [None, 5, 10],
    'model__min_samples_split': [2, 5]
}

print("Running Grid Search to find optimal model parameters...")
grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

# Evaluate
y_pred = best_model.predict(X_test)
print(f"Optimized R² Score: {r2_score(y_test, y_pred):.4f}")
print(f"Best Parameters: {grid_search.best_params_}")

# Save the trained model to disk (Serialization)
joblib.dump(best_model, 'student_model.pkl')
print("Model serialized and saved as 'student_model.pkl'")