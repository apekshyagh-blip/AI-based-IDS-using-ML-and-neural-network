import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import json

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# Load datasets
train_df = pd.read_csv("KDDTrain.csv")
test_df = pd.read_csv("KDDTest.csv")

# Use all feature columns except the last two: 'label' and 'attack_type'
X_train = train_df.iloc[:, :-2].values.astype(np.float32)
y_train = train_df["label"].values.astype(np.float32)  # 0/1 labels
X_test = test_df.iloc[:, :-2].values.astype(np.float32)
y_test = test_df["label"].values.astype(np.float32)  # 0/1 labels

# Convert to PyTorch tensors
X_train_tensor = torch.from_numpy(X_train)
y_train_tensor = torch.from_numpy(y_train)
X_test_tensor = torch.from_numpy(X_test)
y_test_tensor = torch.from_numpy(y_test)

# Create Dataloaders
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(dataset=train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=128, shuffle=False)

input_dim = X_train.shape[1]  # number of features


#Define Neural Network
class KDDModel(nn.Module):
    def __init__(self, input_dim):
        super(KDDModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(64, 1)  # single logit output

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        return x


model = KDDModel(input_dim).to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 10

for epoch in range(num_epochs):
    model.train()
    for features, labels in train_loader:
        features = features.to(device)
        labels = labels.to(device)

        outputs = model(features).squeeze(1)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Evaluation each epoch
    model.eval()
    all_true = []
    all_pred = []
    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            labels = labels.to(device)

            logits = model(features).squeeze(1)
            probs = torch.sigmoid(logits)
            predicted = (probs > 0.5).float()

            all_true.extend(labels.cpu().numpy())
            all_pred.extend(predicted.cpu().numpy())

    acc = accuracy_score(all_true, all_pred)
    prec = precision_score(all_true, all_pred, average='macro', zero_division=0)
    rec = recall_score(all_true, all_pred, average='macro', zero_division=0)
    f1 = f1_score(all_true, all_pred, average='macro', zero_division=0)

    print(f'Epoch [{epoch + 1}/{num_epochs}], '
          f'Loss: {loss.item():.4f}, '
          f'Accuracy: {acc:.4f}, Precision: {prec:.4f}, '
          f'Recall: {rec:.4f}, F1: {f1:.4f}')

# Save model
torch.save(model.state_dict(), 'KDDModel.pth')

#SAVE RESULTS TO JSON (Part 3 output)
results_part3 = {
    'nn_accuracy': float(acc),
    'nn_precision': float(prec),
    'nn_recall': float(rec),
    'nn_f1': float(f1)
}

with open('results_nnm.json', 'w') as f:
    json.dump(results_part3, f)

print("results_nnm.json saved successfully!")