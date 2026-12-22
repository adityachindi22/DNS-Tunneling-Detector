
import pandas as pd
from sklearn.model_selection import train_test_split

print("Loading processed dataset...")

data = pd.read_csv("dataset/processed_dns.csv")

# Separate input features and target label
X = data.drop(columns=["Label"])
y = data["Label"]

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDataset splitting completed!")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())

print("\nNumber of input features:", X_train.shape[1])
