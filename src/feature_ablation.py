
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

data = pd.read_csv("dataset/processed_dns.csv")

X = data.drop(columns=["Label"])
y = data["Label"]

# Remove the most important feature
X = X.drop(columns=["PacketLengthMode"])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

print("Training model without PacketLengthMode...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nAccuracy without PacketLengthMode:")
print(accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Benign", "Malicious"]
))

print("\nFeature ablation test completed!")
