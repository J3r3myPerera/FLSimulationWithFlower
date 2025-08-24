import flwr as fl
import torch
from model import SimpleNN, generate_data, create_data_loaders, evaluate
import numpy as np
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt

class FlowerServer:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize global model
        self.model = SimpleNN().to(self.device)
        
        # Generate test data for server evaluation
        X_train, X_test, y_train, y_test = generate_data(
            n_samples=1000, 
            random_state=999  # Different from clients
        )
        
        # Create test data loader
        _, self.test_loader = create_data_loaders(
            X_train, X_test, y_train, y_test
        )
        
        # Store metrics for plotting
        self.train_losses = []
        self.test_accuracies = []
        
    def get_parameters(self, config):
        """Get model parameters as a list of NumPy arrays"""
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]
    
    def set_parameters(self, parameters):
        """Set model parameters from a list of NumPy arrays"""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict)
    
    def aggregate_fit(self, server_round, results, failures):
        """Aggregate model weights using weighted average"""
        if not results:
            return None, {}
        
        # Aggregate parameters using weighted average
        weights_results = [r.parameters for r in results]
        weights_prime = aggregate_parameters(weights_results)
        
        # Update global model
        self.set_parameters(weights_prime)
        
        # Evaluate global model
        loss, accuracy = evaluate(self.model, self.test_loader, device=self.device)
        
        # Store metrics
        self.test_accuracies.append(accuracy)
        
        print(f"Round {server_round}: Global model accuracy = {accuracy:.4f}")
        
        return weights_prime, {}
    
    def aggregate_evaluate(self, server_round, results, failures):
        """Aggregate evaluation metrics"""
        if not results:
            return None, {}
        
        # Aggregate losses
        loss_aggregated = sum(r.loss * r.num_examples for r in results) / sum(r.num_examples for r in results)
        
        # Aggregate accuracies
        accuracy_aggregated = sum(r.metrics["accuracy"] * r.num_examples for r in results) / sum(r.num_examples for r in results)
        
        # Store aggregated loss
        self.train_losses.append(loss_aggregated)
        
        print(f"Round {server_round}: Aggregated loss = {loss_aggregated:.4f}, accuracy = {accuracy_aggregated:.4f}")
        
        return loss_aggregated, {"accuracy": accuracy_aggregated}
    
    def evaluate(self, server_round, parameters, config):
        """Evaluate the global model"""
        self.set_parameters(parameters)
        loss, accuracy = evaluate(self.model, self.test_loader, device=self.device)
        return loss, len(self.test_loader.dataset), {"accuracy": accuracy}
    
    def plot_metrics(self):
        """Plot training metrics"""
        plt.figure(figsize=(12, 4))
        
        # Plot test accuracy
        plt.subplot(1, 2, 1)
        plt.plot(self.test_accuracies, 'b-', label='Test Accuracy')
        plt.title('Global Model Test Accuracy')
        plt.xlabel('Round')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)
        
        # Plot training loss
        plt.subplot(1, 2, 2)
        plt.plot(self.train_losses, 'r-', label='Training Loss')
        plt.title('Aggregated Training Loss')
        plt.xlabel('Round')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('federated_learning_metrics.png')
        plt.show()

def aggregate_parameters(parameters_list):
    """Aggregate parameters using weighted average"""
    # Initialize aggregated parameters
    aggregated_params = []
    
    # Get the first set of parameters to determine structure
    first_params = parameters_list[0]
    
    # Aggregate each parameter
    for param_idx in range(len(first_params)):
        # Stack all parameters for this layer
        stacked_params = np.stack([params[param_idx] for params in parameters_list])
        
        # Take the mean (simple average)
        aggregated_param = np.mean(stacked_params, axis=0)
        aggregated_params.append(aggregated_param)
    
    return aggregated_params

def main():
    """Start Flower server"""
    # Create server
    server = FlowerServer()
    
    # Define strategy
    strategy = fl.server.strategy.FedAvg(
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=2,
        evaluate_fn=server.evaluate,
        on_fit_config_fn=lambda _: {"epochs": 5},
        on_evaluate_config_fn=lambda _: {"epochs": 1},
    )
    
    # Start server
    fl.server.start_server(
        server_address="localhost:8080",
        config=fl.server.ServerConfig(num_rounds=10),
        strategy=strategy
    )
    
    # Plot metrics after training
    server.plot_metrics()

if __name__ == "__main__":
    main()
