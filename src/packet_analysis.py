
import pandas as pd

data = pd.read_csv("dataset/processed_dns.csv")

print("BENIGN PacketLengthMode distribution")
print("-------------------------------------")

benign = data[data["Label"] == 0]

print(
    benign["PacketLengthMode"]
    .value_counts()
    .head(15)
)

print("\nMALICIOUS PacketLengthMode distribution")
print("---------------------------------------")

malicious = data[data["Label"] == 1]

print(
    malicious["PacketLengthMode"]
    .value_counts()
    .head(15)
)

print("\nPacket length analysis completed!")
