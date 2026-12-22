import pandas as pd

print("Loading Level 2 datasets...")

# Load benign and malicious traffic
benign = pd.read_csv("dataset/l2-benign.csv")
malicious = pd.read_csv("dataset/l2-malicious.csv")

# Combine both datasets
data = pd.concat([benign, malicious], ignore_index=True)

print("\nCombined dataset shape:", data.shape)

# Remove columns that identify individual hosts or timestamps
data.drop(
    columns=["SourceIP", "DestinationIP", "TimeStamp"],
    inplace=True
)

# Convert labels into numerical values
data["Label"] = data["Label"].map({
    "Benign": 0,
    "Malicious": 1
})

# Check the prepared dataset
print("\nLabel distribution:")
print(data["Label"].value_counts())

print("\nMissing values:")
print(data.isnull().sum()[data.isnull().sum() > 0])

print("\nFinal dataset shape:", data.shape)

# Save the prepared dataset
data.to_csv("dataset/processed_dns.csv", index=False)

print("\nPreprocessing completed successfully!")
print("Saved as dataset/processed_dns.csv")