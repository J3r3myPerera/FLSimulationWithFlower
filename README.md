# Federated Learning with Flower Framework

This project demonstrates a simple federated learning setup using the Flower framework. It implements a distributed machine learning system where multiple clients train a shared model without sharing their local data.

## 🏗️ Project Structure

```
FLSimulation/
├── model.py              # Neural network model and utility functions
├── client.py             # Flower client implementation
├── server.py             # Flower server implementation
├── run_federated_learning.py  # Main script to run the simulation
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Federated Learning Simulation

```bash
python run_federated_learning.py
```

This will start:
- 1 central server
- 3 clients
- 10 rounds of federated learning
- Automatic plotting of training metrics

## 📊 What This Project Demonstrates

### Federated Learning Concepts

1. **Distributed Training**: Multiple clients train on their local data
2. **Privacy Preservation**: No raw data is shared between clients
3. **Model Aggregation**: Server combines model updates from all clients
4. **Centralized Coordination**: Server orchestrates the training process

### Technical Implementation

- **Model**: Simple 3-layer neural network for binary classification
- **Data**: Synthetic classification data (different for each client)
- **Framework**: Flower (flwr) for federated learning
- **Deep Learning**: PyTorch for model implementation
- **Visualization**: Matplotlib for training metrics

## 🔧 How It Works

### 1. Server Setup
- Initializes a global model
- Waits for clients to connect
- Orchestrates training rounds
- Aggregates model updates from clients

### 2. Client Training
- Each client has its own local dataset
- Trains the model on local data
- Sends model parameters (not data) to server
- Receives updated global model

### 3. Model Aggregation
- Server averages model parameters from all clients
- Updates global model
- Distributes updated model to clients

### 4. Evaluation
- Server evaluates global model on test data
- Tracks training progress and accuracy
- Generates visualization of results

## 📈 Expected Output

The simulation will show:
- Training progress for each round
- Global model accuracy improvements
- Final training metrics plot saved as `federated_learning_metrics.png`

## 🛠️ Customization

### Modify Number of Clients
Edit `run_federated_learning.py`:
```python
num_clients = 5  # Change from 3 to desired number
```

### Change Training Parameters
Edit `server.py`:
```python
strategy = fl.server.strategy.FedAvg(
    min_fit_clients=2,        # Minimum clients per round
    min_evaluate_clients=2,   # Minimum clients for evaluation
    min_available_clients=2,  # Minimum available clients
    # ...
)
```

### Adjust Model Architecture
Edit `model.py`:
```python
class SimpleNN(nn.Module):
    def __init__(self, input_size=20, hidden_size=128, num_classes=2):  # Modify parameters
        # ...
```

### Change Data Generation
Edit `model.py`:
```python
def generate_data(n_samples=1000, n_features=20, n_classes=2, random_state=42):
    # Modify data generation parameters
```

## 🔍 Understanding the Code

### Key Components

1. **SimpleNN**: A simple feedforward neural network
2. **FlowerClient**: Implements Flower's NumPyClient interface
3. **FlowerServer**: Custom server with aggregation and evaluation
4. **Data Generation**: Synthetic data with different distributions per client

### Federated Learning Flow

1. Server initializes global model
2. Clients connect and receive initial model
3. Each client trains on local data
4. Clients send model updates to server
5. Server aggregates updates (FedAvg)
6. Server distributes updated model
7. Process repeats for multiple rounds

## 📚 Learning Resources

- [Flower Documentation](https://flower.dev/docs/)
- [Federated Learning Tutorial](https://flower.dev/docs/tutorial/)
- [PyTorch Documentation](https://pytorch.org/docs/)

## 🤝 Contributing

Feel free to extend this project with:
- Different model architectures
- Real-world datasets
- Advanced aggregation strategies
- Privacy-preserving techniques
- Performance optimizations

## 📄 License

This project is open source and available under the MIT License.
