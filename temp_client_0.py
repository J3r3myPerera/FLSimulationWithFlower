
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
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]
    
    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict)
    
    def fit(self, parameters, config):
        self.set_parameters(parameters)
        loss = train(self.model, self.train_loader, epochs=5, device=self.device)
        return self.get_parameters(config), len(self.train_loader.dataset), {"loss": loss}
    
    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss, accuracy = evaluate(self.model, self.test_loader, device=self.device)
        return loss, len(self.test_loader.dataset), {"accuracy": accuracy}

if __name__ == "__main__":
    client = FlowerClient(client_id=0)
    fl.client.start_numpy_client(
        server_address="localhost:8080",
        client=client
    )
