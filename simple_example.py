#!/usr/bin/env python3
"""
Simple Federated Learning Example

This is a simplified version that demonstrates the core concepts
of federated learning using Flower and PyTorch.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import flwr as fl
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Simple neural network
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(20, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 2)
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

# Generate synthetic data
def generate_client_data(client_id, n_samples=300):
    """Generate different data for each client"""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=20,
        n_classes=2,
        n_clusters_per_class=1,
        random_state=42 + client_id
    )
    
    # Split and scale
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test

# Flower client
class FlowerClient(fl.client.NumPyClient):
    def __init__(self, client_id):
        self.client_id = client_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Generate data
        X_train, X_test, y_train, y_test = generate_client_data(client_id)
        
        # Convert to tensors
        self.X_train = torch.FloatTensor(X_train)
        self.y_train = torch.LongTensor(y_train)
        self.X_test = torch.FloatTensor(X_test)
        self.y_test = torch.LongTensor(y_test)
        
        # Initialize model
        self.model = SimpleModel().to(self.device)
        
        print(f"Client {client_id}: {len(X_train)} training samples")
    
    def get_parameters(self, config):
        """Get model parameters"""
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]
    
    def set_parameters(self, parameters):
        """Set model parameters"""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict)
    
    def fit(self, parameters, config):
        """Train the model"""
        self.set_parameters(parameters)
        
        # Training setup
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        
        # Training loop
        self.model.train()
        for epoch in range(3):  # 3 epochs per round
            optimizer.zero_grad()
            outputs = self.model(self.X_train.to(self.device))
            loss = criterion(outputs, self.y_train.to(self.device))
            loss.backward()
            optimizer.step()
        
        return self.get_parameters(config), len(self.X_train), {"loss": loss.item()}
    
    def evaluate(self, parameters, config):
        """Evaluate the model"""
        self.set_parameters(parameters)
        
        # Evaluation
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(self.X_test.to(self.device))
            loss = nn.CrossEntropyLoss()(outputs, self.y_test.to(self.device))
            _, predicted = torch.max(outputs.data, 1)
            accuracy = (predicted == self.y_test.to(self.device)).sum().item() / len(self.y_test)
        
        return loss.item(), len(self.X_test), {"accuracy": accuracy}

def main():
    """Run a simple federated learning example"""
    print("🌺 Simple Federated Learning Example")
    print("=" * 40)
    
    # Create and start client
    client = FlowerClient(client_id=0)
    
    # Start Flower client
    fl.client.start_numpy_client(
        server_address="localhost:8080",
        client=client
    )

if __name__ == "__main__":
    main()
