import pickle
import socket
import pandas as pd

HOST = '127.0.0.1'
PORT = 65432

# Load test dataset
test_df = pd.read_csv("KDDTest.csv")

# Select a test sample
sample = test_df.iloc[8]
true_label = sample["label"]  # 0 = normal, 1 = attack3

# Remove label + attack type to match server requirements
sample_features = sample.drop(["label", "attack_type"])

# Convert to dictionary for network transfer
sample_dict = sample_features.to_dict()

# Create client socket
client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client_socket.connect((HOST, PORT))
print(f'Connected to server {HOST}:{PORT}')

# Send feature dict to server
client_socket.send(pickle.dumps(sample_dict))
print('Sample traffic sent.')

# Receive model predictions
response_bytes = client_socket.recv(4096)
response = pickle.loads(response_bytes)

print('\nServer response:', response)
print('True label (0=normal, 1=attack):', true_label)

client_socket.close()