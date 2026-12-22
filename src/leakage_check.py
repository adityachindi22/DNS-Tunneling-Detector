
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

data = pd.read_csv("dataset/processed_dns.csv")

X = data.drop(columns=["Label"])
y = data["Label"]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("Checking individual feature performance...\n")

results = []

for feature in X.columns:

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", DecisionTreeClassifier(
            max_depth=3,
            random_state=42
        ))
    ])

    scores = cross_val_score(
        model,
        X[[feature]],
        y,
        cv=cv,
        scoring="accuracy",
        n_jobs=1
    )

    results.append({
        "Feature": feature,
        "Accuracy": scores.mean()
    })

result_df = pd.DataFrame(results)

result_df = result_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("Top 15 individual features:")
print(result_df.head(15).to_string(index=False))

print("\nLeakage investigation completed!")
