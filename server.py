import socket
import pickle
import pandas as pd
import numpy as np
import joblib

HOST = '127.0.0.1'
PORT = 65432

# Load the best saved model
model = joblib.load('best_model_selection.pkl')  # Decision tree chosen earlier

# Load training data to get correct feature column order
train_df = pd.read_csv("KDDTrain.csv")
feature_cols = train_df.columns[:-2]  # all columns except label & attack_type


def run_server():
    # Create socket
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.bind((HOST, PORT))
    server_socket.listen(1)

    print(f"Server listening on {HOST}:{PORT} ...")

    while True:
        client_socket, (client_host, client_port) = server_socket.accept()
        print(f"Connection from {client_host}:{client_port}")

        data = client_socket.recv(4096)
        if not data:
            client_socket.close()
            continue

        # Convert incoming dict to DataFrame
        sample_dict = pickle.loads(data)
        sample_df = pd.DataFrame([sample_dict])

        # Reindex to match training feature order
        sample_df = sample_df.reindex(columns=feature_cols, fill_value=0)

        # Make prediction
        pred = model.predict(sample_df)[0]  # 0 or 1

        # Map numeric label to string
        status = "Normal" if pred == 0 else "Attack"

        response = {
            "prediction_label": int(pred),
            "prediction_status": status
        }

        # Send response
        client_socket.sendall(pickle.dumps(response))
        print("Sent prediction:", response)

        client_socket.close()


if __name__ == "__main__":
    run_server()