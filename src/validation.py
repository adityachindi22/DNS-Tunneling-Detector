
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

print("Loading dataset...")

data = pd.read_csv("dataset/processed_dns.csv")

X = data.drop(columns=["Label"])
y = data["Label"]

# Create model pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# 5-fold stratified validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nRunning 5-fold cross-validation...")
print("This may take some time.")

results = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring=["accuracy", "precision", "recall", "f1"],
    n_jobs=1
)

print("\nCross-validation results:")

for metric in ["accuracy", "precision", "recall", "f1"]:
    scores = results["test_" + metric]

    print(
        f"{metric.capitalize()}: "
        f"{scores.mean():.4f} "
        f"(+/- {scores.std():.4f})"
    )

print("\nValidation completed!")
