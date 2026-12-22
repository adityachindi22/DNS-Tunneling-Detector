
import pandas as pd

print("Loading processed dataset...")

data = pd.read_csv("dataset/processed_dns.csv")

# Check duplicate records including labels
total_duplicates = data.duplicated().sum()

# Check duplicate feature records, excluding labels
feature_data = data.drop(columns=["Label"])
feature_duplicates = feature_data.duplicated().sum()

print("\nDuplicate Analysis")
print("--------------------------")

print("Total records:", len(data))
print("Duplicate complete records:", total_duplicates)
print("Duplicate feature records:", feature_duplicates)

print("\nDuplicate check completed!")
