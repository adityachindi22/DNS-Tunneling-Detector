
import pandas as pd
import joblib

print("Loading trained model...")

model = joblib.load("models/dns_model.pkl")

# Get feature names
feature_names = model.feature_names_in_

# Extract Random Forest classifier
classifier = model.named_steps["classifier"]

# Get feature importance
importance = classifier.feature_importances_

# Create importance table
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

# Sort by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Important Features:")
print(importance_df.head(15).to_string(index=False))

# Save results
importance_df.to_csv(
    "models/feature_importance.csv",
    index=False
)

print("\nFeature importance saved successfully!")
