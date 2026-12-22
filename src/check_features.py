
import pandas as pd

data = pd.read_csv("dataset/processed_dns.csv")

print("Comparing benign and malicious traffic...\n")

features = [
    "PacketLengthMode",
    "PacketLengthMean",
    "FlowBytesReceived",
    "FlowBytesSent",
    "Duration"
]

for feature in features:

    print("\nFeature:", feature)
    print("-" * 50)

    print(
        data.groupby("Label")[feature]
        .describe()
        .round(3)
    )

print("\nFeature comparison completed!")
