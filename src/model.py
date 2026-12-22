
import pandas as pd
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("Loading dataset...")

data = pd.read_csv("dataset/processed_dns.csv")

X = data.drop(columns=["Label"])
y = data["Label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Random Forest model...")

# Build preprocessing and model pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# Train model
model.fit(X_train, y_train)

print("\nModel training completed!")

# Make predictions
y_pred = model.predict(X_test)


# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, average="weighted", zero_division=0
)

recall = recall_score(
    y_test, y_pred, average="weighted", zero_division=0
)

f1 = f1_score(
    y_test, y_pred, average="weighted", zero_division=0
)

print("\nMODEL PERFORMANCE")
print("-------------------------")
print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-Score:  {f1 * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Benign", "Malicious"]
))

# Save model performance metrics
metrics = {
    "accuracy": round(accuracy * 100, 2),
    "precision": round(precision * 100, 2),
    "recall": round(recall * 100, 2),
    "f1_score": round(f1 * 100, 2)
}

with open("models/model_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nModel performance metrics saved successfully!")

print("\nConfusion Matrix:")

cm = confusion_matrix(y_test, y_pred)

print(cm)

# Save confusion matrix
confusion_data = {
    "matrix": cm.tolist(),
    "labels": ["Benign", "Malicious"]
}

with open("models/confusion_matrix.json", "w") as file:
    json.dump(confusion_data, file, indent=4)

print("\nConfusion matrix saved successfully!")
# Save trained model
joblib.dump(model, "models/dns_model.pkl")

print("\nModel saved successfully!")
