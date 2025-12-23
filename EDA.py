import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

train = pd.read_csv("KDDTrain.csv")
test = pd.read_csv("KDDTest.csv")

print("Training dataset shape:", train.shape)
print("Testing dataset shape:", test.shape)

print(train.describe())

# Overall label distribution (whatever encoding is used)
train_counts = train["label"].value_counts()
train_percent = (train_counts / len(train)) * 100
print("Train label distribution (%):")
print(train_percent)

#Training Data Bar Chart
plt.figure(figsize=(8, 5))
train_counts.plot(kind="bar")
plt.title("Training Data: Normal vs Attack")
plt.xlabel("Label")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

#Testing Data Bar Chart
test_counts = test["label"].value_counts()
plt.figure(figsize=(8, 5))
test_counts.plot(kind="bar")
plt.title("Testing Data: Normal vs Attack")
plt.xlabel("Label")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# Correlation heatmap on numeric columns
plt.figure(figsize=(12, 10))
sns.heatmap(train.select_dtypes(include="number").corr(), annot=True)
plt.title("Correlation Heatmap (Training Dataset)")
plt.tight_layout()
plt.show()

# Attack types distribution (only attacks, use attack_type column)
# assuming label == 1 means "attack"
attack_data = train[train["label"] == 1]

attack_counts = attack_data["attack_type"].value_counts()
attack_percent = (attack_counts / attack_counts.sum()) * 100

print("Attack type distribution (%):")
print(attack_percent)

#Plotting Attack type distribution on BarChart
plt.figure(figsize=(10, 6))
attack_percent.plot(kind="bar")
plt.title("Attack Type Distribution (Training Dataset)")
plt.xlabel("Attack Type")
plt.ylabel("Percentage (%)")
plt.tight_layout()
plt.show()
