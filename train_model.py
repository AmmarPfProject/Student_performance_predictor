import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Ensure models directory exists
os.makedirs("models", exist_ok=True)

# 1. Load Data
df = pd.read_csv("data/students_dropout_academic_success.csv")

# 2. Data Cleaning & Target Mapping
# Drop 'Enrolled' to make it a strictly binary classification problem
df = df[df['target'] != 'Enrolled'].copy()

# Map: Graduate -> 1 (Pass), Dropout -> 0 (Fail)
df['target'] = df['target'].map({'Graduate': 1, 'Dropout': 0})

# 3. Feature Selection
# We use the top 8 most predictive features to keep the Streamlit UI user-friendly
selected_features = [
    'Curricular units 2nd sem (approved)',
    'Curricular units 2nd sem (grade)',
    'Curricular units 1st sem (approved)',
    'Curricular units 1st sem (grade)',
    'Tuition fees up to date',
    'Scholarship holder',
    'Age at enrollment',
    'Admission grade'
]

X = df[selected_features]
y = df['target']

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Build Pipelines (Scaling + Model)
lr_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(max_iter=1000, random_state=42))
])

rf_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', RandomForestClassifier(n_estimators=100, random_state=42))
])

# 6. Train and Evaluate
models = {'Logistic Regression': lr_pipeline, 'Random Forest': rf_pipeline}

print("--- Model Evaluation Results ---")
for name, pipeline in models.items():
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    print(f"{name} Accuracy: {accuracy * 100:.2f}%")
    
    # Save the trained model
    file_name = name.replace(" ", "_").lower()
    joblib.dump(pipeline, f'models/{file_name}.pkl')

print("\nModels saved successfully in the 'models/' directory.")