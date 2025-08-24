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
        
        print(f"Client {client_id} initialized with {len(X_train)} training samples")
    
    def get_parameters(self, config):
        """Get model parameters as a list of NumPy arrays"""
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]
    
    def set_parameters(self, parameters):
        """Set model parameters from a list of NumPy arrays"""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict)
    
    def fit(self, parameters, config):
        """Train the model using the provided parameters"""
        self.set_parameters(parameters)
        
        # Train the model
        loss = train(self.model, self.train_loader, epochs=5, device=self.device)
        
        # Return updated parameters and training info
        return self.get_parameters(config), len(self.train_loader.dataset), {"loss": loss}
    
    def evaluate(self, parameters, config):
        """Evaluate the model using the provided parameters"""
        self.set_parameters(parameters)
        
        # Evaluate the model
        loss, accuracy = evaluate(self.model, self.test_loader, device=self.device)
        
        # Return evaluation results
        return loss, len(self.test_loader.dataset), {"accuracy": accuracy}

def main():
    """Start Flower client"""
    # Create client
    client = FlowerClient(client_id=0)
    
    # Start client
    fl.client.start_numpy_client(
        server_address="localhost:8080",
        client=client
    )

if __name__ == "__main__":
    main()
