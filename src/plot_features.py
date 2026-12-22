
import pandas as pd
import matplotlib.pyplot as plt

# Load feature importance
data = pd.read_csv("models/feature_importance.csv")

# Select top 10 features
top_features = data.head(10).sort_values(
    by="Importance"
)

# Create graph
plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Network Traffic Features")
plt.title("Top 10 Features for DNS Tunneling Detection")

plt.tight_layout()

# Save graph
plt.savefig(
    "models/feature_importance.png",
    dpi=300
)

plt.show()

print("Feature importance graph saved successfully!")
