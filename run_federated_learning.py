#!/usr/bin/env python3
"""
Federated Learning Simulation using Flower Framework

This script demonstrates a simple federated learning setup with:
- A central server that coordinates training
- Multiple clients that train on local data
- Synthetic classification data
- A simple neural network model

To run this simulation:
1. Install dependencies: pip install -r requirements.txt
2. Run this script: python run_federated_learning.py
"""

import subprocess
import time
import threading
import sys
import os
from typing import List

def run_client(client_id: int, port: int = 8080):
    """Run a Flower client in a separate process"""
    try:
        # Create a modified client script for this specific client
        client_script = f"""
import flwr as fl
import torch
from model import SimpleNN, generate_data, create_data_loaders, train, evaluate
import numpy as np

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, client_id, n_samples=500):
        self.client_id = client_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Generate data for this client (different random state for each client)
        X_train, X_test, y_train, y_test = generate_data(
            n_samples=n_samples, 
            random_state=42 + client_id
        )
        
        # Create data loaders
        self.train_loader, self.test_loader = create_data_loaders(
            X_train, X_test, y_train, y_test
        )
        
        # Initialize model
        self.model = SimpleNN().to(self.device)
        
        print(f"Client {{client_id}} initialized with {{len(X_train)}} training samples")
    
    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]
    
    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {{k: torch.tensor(v) for k, v in params_dict}}
        self.model.load_state_dict(state_dict)
    
    def fit(self, parameters, config):
        self.set_parameters(parameters)
        loss = train(self.model, self.train_loader, epochs=5, device=self.device)
        return self.get_parameters(config), len(self.train_loader.dataset), {{"loss": loss}}
    
    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss, accuracy = evaluate(self.model, self.test_loader, device=self.device)
        return loss, len(self.test_loader.dataset), {{"accuracy": accuracy}}

if __name__ == "__main__":
    client = FlowerClient(client_id={client_id})
    fl.client.start_numpy_client(
        server_address="localhost:{port}",
        client=client
    )
"""
        
        # Write the client script to a temporary file
        script_filename = f"temp_client_{client_id}.py"
        with open(script_filename, "w") as f:
            f.write(client_script)
        
        # Run the client
        subprocess.run([sys.executable, script_filename], check=True)
        
        # Clean up
        os.remove(script_filename)
        
    except subprocess.CalledProcessError as e:
        print(f"Client {client_id} failed: {e}")
    except Exception as e:
        print(f"Error running client {client_id}: {e}")

def run_server():
    """Run the Flower server"""
    try:
        subprocess.run([sys.executable, "server.py"], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Server failed: {e}")
    except Exception as e:
        print(f"Error running server: {e}")

def main():
    """Main function to run the federated learning simulation"""
    print("🚀 Starting Federated Learning Simulation")
    print("=" * 50)
    
    # Number of clients to run
    num_clients = 3
    
    print(f"📊 Setting up {num_clients} clients and 1 server")
    print("🔧 Starting server...")
    
    # Start server in a separate thread
    server_thread = threading.Thread(target=run_server)
    server_thread.daemon = True
    server_thread.start()
    
    # Wait a moment for server to start
    time.sleep(3)
    
    print("👥 Starting clients...")
    
    # Start clients in separate threads
    client_threads = []
    for i in range(num_clients):
        client_thread = threading.Thread(target=run_client, args=(i,))
        client_thread.daemon = True
        client_thread.start()
        client_threads.append(client_thread)
        time.sleep(1)  # Stagger client starts
    
    print("⏳ Waiting for federated learning to complete...")
    print("📈 Training progress will be displayed above")
    print("💾 Results will be saved to 'federated_learning_metrics.png'")
    
    # Wait for server to complete
    server_thread.join()
    
    print("✅ Federated learning simulation completed!")
    print("📊 Check 'federated_learning_metrics.png' for training metrics")

if __name__ == "__main__":
    main()
