# CodeAlpha Internship
# Task 1: Credit Scoring Model

import pandas as pd
import joblib

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("===================================")
print("      CREDIT SCORING MODEL")
print("===================================")

# Step 1: Load Dataset
print("\nLoading Dataset...")

dataset = fetch_ucirepo(id=144)

X = dataset.data.features
y = dataset.data.targets.iloc[:, 0]

# Convert target labels
y = y.astype(str).str.strip()

if set(y.unique()).issubset({"1", "2"}):
    y = y.map({"1": "Good", "2": "Bad"})

print("Dataset Loaded Successfully!")
print("Total Records:", len(X))
print("Total Features:", X.shape[1])

# Step 2: Identify column types
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns

# Step 3: Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Step 4: Create Machine Learning Model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Step 5: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Model...")

# Step 6: Train Model
model.fit(X_train, y_train)

print("Model Training Completed!")

# Step 7: Make Predictions
predictions = model.predict(X_test)

# Step 8: Evaluate Model
accuracy = accuracy_score(y_test, predictions)

print("\n===================================")
print("        MODEL RESULTS")
print("===================================")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Step 9: Save Model
joblib.dump(model, "credit_scoring_model.pkl")

print("\nModel Saved Successfully!")
print("File: credit_scoring_model.pkl")

print("\nProject Completed Successfully!")