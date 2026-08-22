import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Load model and data
model = joblib.load('student_model.pkl')
df = pd.read_csv('student_data.csv').fillna(0) # simplified for viz
X = df.drop('expected_score', axis=1)

# Extract the actual Random Forest model from the Pipeline
rf_model = model.named_steps['model']
scaler = model.named_steps['scaler']
X_scaled = scaler.transform(X)

# Calculate SHAP values
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_scaled)

# Plot summary
shap.summary_plot(shap_values, X, feature_names=X.columns, show=False)
plt.title("Feature Impact on Student Score Prediction")
plt.tight_layout()
plt.savefig('shap_feature_importance.png')
print("Explainability plot saved as 'shap_feature_importance.png'")