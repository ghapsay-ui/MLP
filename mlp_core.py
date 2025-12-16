"""
Multi-Layer Perceptron Core Implementation with Momentum
Implements forward propagation, backpropagation with momentum, and training
"""
import numpy as np
from activation_functions import get_activation


class NeuralLayer:
    """
    Represents a single layer in the neural network with momentum support
    
    Attributes:
        n_inputs: Number of input features
        n_neurons: Number of neurons in this layer
        activation: Activation function name
        weights: Weight matrix (n_neurons × n_inputs)
        biases: Bias vector (n_neurons × 1)
        velocity_W: Momentum velocity for weights
        velocity_b: Momentum velocity for biases
    """
    
    def __init__(self, n_inputs, n_neurons, activation='sigmoid'):
        """
        Initialize layer with random weights and zero velocities
        
        Uses Xavier/Glorot initialization for better convergence
        """
        self.n_inputs = n_inputs
        self.n_neurons = n_neurons
        self.activation_name = activation
        self.activation_func = get_activation(activation)
        
        # Xavier initialization: weights ~ N(0, 2/(n_in + n_out))
        limit = np.sqrt(2.0 / (n_inputs + n_neurons))
        self.weights = np.random.randn(n_neurons, n_inputs) * limit
        self.biases = np.zeros((n_neurons, 1))
        
        # Initialize velocity for momentum (as shown in the image)
        self.velocity_W = np.zeros_like(self.weights)
        self.velocity_b = np.zeros_like(self.biases)
        
        # Cache for backpropagation
        self.inputs = None
        self.z = None  # Weighted sum before activation
        self.a = None  # Activation output
        
        # Gradients
        self.dW = None
        self.db = None
    
    def forward(self, inputs):
        """
        Forward propagation through the layer
        
        Args:
            inputs: Input array (n_inputs × m) for m samples
            
        Returns:
            Activation output (n_neurons × m)
        """
        # Store inputs for backpropagation
        self.inputs = inputs
        
        # Compute weighted sum: Z = W·X + b
        self.z = np.dot(self.weights, inputs) + self.biases
        
        # Apply activation function: A = σ(Z)
        self.a = self.activation_func.forward(self.z)
        
        return self.a
    
    def backward(self, dA, learning_rate, momentum=0.9):
        """
        Backpropagation through the layer with momentum optimization
        
        Args:
            dA: Gradient of loss w.r.t. activation output (n_neurons × m)
            learning_rate: Learning rate for weight update
            momentum: Momentum coefficient (default 0.9)
            
        Returns:
            Gradient of loss w.r.t. inputs (n_inputs × m)
        """
        m = dA.shape[1]  # Number of samples
        
        # Compute gradient of activation: dZ = dA ⊙ σ'(Z)
        dZ = dA * self.activation_func.backward(self.z)
        
        # Compute weight gradient: dW = (1/m) · dZ · X^T
        self.dW = (1 / m) * np.dot(dZ, self.inputs.T)
        
        # Compute bias gradient: db = (1/m) · sum(dZ)
        self.db = (1 / m) * np.sum(dZ, axis=1, keepdims=True)
        
        # Compute input gradient for previous layer: dX = W^T · dZ
        dX = np.dot(self.weights.T, dZ)
        
        # === MOMENTUM UPDATE (as shown in the image) ===
        # Update velocity: v = momentum * v - learning_rate * gradient
        self.velocity_W = momentum * self.velocity_W - learning_rate * self.dW
        self.velocity_b = momentum * self.velocity_b - learning_rate * self.db
        
        # Apply velocity to weights: W = W + v
        self.weights += self.velocity_W
        self.biases += self.velocity_b
        
        return dX


class MultiLayerPerceptron:
    """
    Multi-Layer Perceptron Neural Network with Momentum Support
    
    Supports arbitrary architecture with multiple hidden layers
    """
    
    def __init__(self, layer_sizes, activations=None, learning_rate=0.1, momentum=0.9):
        """
        Initialize MLP with specified architecture
        
        Args:
            layer_sizes: List of layer sizes [input, hidden1, hidden2, ..., output]
            activations: List of activation functions for each layer
            learning_rate: Learning rate for gradient descent
            momentum: Momentum coefficient for optimization (0.0 to 1.0)
        """
        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.layers = []
        
        # Default activations: tanh for hidden, sigmoid for output
        if activations is None:
            activations = ['tanh'] * (len(layer_sizes) - 2) + ['sigmoid']
        
        # Create layers
        for i in range(len(layer_sizes) - 1):
            layer = NeuralLayer(
                n_inputs=layer_sizes[i],
                n_neurons=layer_sizes[i + 1],
                activation=activations[i]
            )
            self.layers.append(layer)
        
        # Training history
        self.loss_history = []
        self.accuracy_history = []
    
    def forward(self, X):
        """
        Forward propagation through entire network
        
        Args:
            X: Input data (n_features × m_samples)
            
        Returns:
            Network output (n_output × m_samples)
        """
        a = X
        for layer in self.layers:
            a = layer.forward(a)
        return a
    
    def compute_loss(self, Y_pred, Y_true):
        """
        Compute binary cross-entropy loss
        
        Loss = -1/m · Σ[y·log(ŷ) + (1-y)·log(1-ŷ)]
        """
        m = Y_true.shape[1]
        
        # Clip predictions to prevent log(0)
        Y_pred = np.clip(Y_pred, 1e-10, 1 - 1e-10)
        
        loss = -np.mean(Y_true * np.log(Y_pred) + 
                       (1 - Y_true) * np.log(1 - Y_pred))
        
        return loss
    
    def backward(self, Y_pred, Y_true):
        """
        Backpropagation through entire network with momentum
        
        Args:
            Y_pred: Predicted output (n_output × m)
            Y_true: True labels (n_output × m)
        """
        # Compute gradient of loss w.r.t. output
        # For binary cross-entropy with sigmoid: dL/dA = (A - Y) / (A(1-A))
        # Simplified: dA = Y_pred - Y_true
        dA = Y_pred - Y_true
        
        # Backpropagate through layers in reverse with momentum
        for layer in reversed(self.layers):
            dA = layer.backward(dA, self.learning_rate, self.momentum)
    
    def train_step(self, X, Y):
        """
        Single training iteration (forward + backward + update)
        
        Args:
            X: Input data (n_features × m_samples)
            Y: True labels (n_output × m_samples)
            
        Returns:
            loss: Current loss value
        """
        # Forward pass
        Y_pred = self.forward(X)
        
        # Compute loss
        loss = self.compute_loss(Y_pred, Y)
        
        # Backward pass and update (with momentum)
        self.backward(Y_pred, Y)
        
        return loss
    
    def train(self, X, Y, epochs=1000, verbose=True):
        """
        Train the network for specified number of epochs
        
        Args:
            X: Training data (n_features × m_samples)
            Y: Training labels (n_output × m_samples)
            epochs: Number of training iterations
            verbose: Print progress
        """
        for epoch in range(epochs):
            # Training step
            loss = self.train_step(X, Y)
            
            # Calculate accuracy
            Y_pred = self.forward(X)
            predictions = (Y_pred > 0.5).astype(int)
            accuracy = np.mean(predictions == Y)
            
            # Store history
            self.loss_history.append(loss)
            self.accuracy_history.append(accuracy)
            
            # Print progress
            if verbose and (epoch % 100 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch}/{epochs} - Loss: {loss:.4f} - Accuracy: {accuracy:.4f}")
    
    def predict(self, X):
        """
        Make predictions on new data
        
        Args:
            X: Input data (n_features × m_samples)
            
        Returns:
            Binary predictions (0 or 1)
        """
        Y_pred = self.forward(X)
        return (Y_pred > 0.5).astype(int)
    
    def get_architecture_summary(self):
        """Return human-readable architecture description"""
        summary = []
        summary.append(f"Input Layer: {self.layer_sizes[0]} neurons")
        
        for i, layer in enumerate(self.layers[:-1]):
            summary.append(f"Hidden Layer {i+1}: {layer.n_neurons} neurons ({layer.activation_name})")
        
        output_layer = self.layers[-1]
        summary.append(f"Output Layer: {output_layer.n_neurons} neurons ({output_layer.activation_name})")
        summary.append(f"\nOptimization:")
        summary.append(f"  Learning Rate: {self.learning_rate}")
        summary.append(f"  Momentum: {self.momentum}")
        
        return "\n".join(summary)
