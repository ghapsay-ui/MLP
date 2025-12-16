"""
Activation Functions Module
Implements common activation functions with their derivatives
"""
import numpy as np

class ActivationFunction:
    """Base class for activation functions"""
    
    @staticmethod
    def forward(x):
        """Compute activation output"""
        raise NotImplementedError
    
    @staticmethod
    def backward(x):
        """Compute derivative for backpropagation"""
        raise NotImplementedError


class Sigmoid(ActivationFunction):
    """
    Sigmoid activation: σ(x) = 1 / (1 + e^(-x))
    Range: (0, 1)
    Use: Binary classification output layer
    """
    
    @staticmethod
    def forward(x):
        # Clip to prevent overflow
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    @staticmethod
    def backward(x):
        # Derivative: σ'(x) = σ(x) * (1 - σ(x))
        s = Sigmoid.forward(x)
        return s * (1 - s)


class Tanh(ActivationFunction):
    """
    Hyperbolic tangent: tanh(x)
    Range: (-1, 1)
    Use: Hidden layers (zero-centered)
    """
    
    @staticmethod
    def forward(x):
        return np.tanh(x)
    
    @staticmethod
    def backward(x):
        # Derivative: tanh'(x) = 1 - tanh²(x)
        return 1 - np.tanh(x) ** 2


class ReLU(ActivationFunction):
    """
    Rectified Linear Unit: ReLU(x) = max(0, x)
    Range: [0, ∞)
    Use: Hidden layers (fast training)
    """
    
    @staticmethod
    def forward(x):
        return np.maximum(0, x)
    
    @staticmethod
    def backward(x):
        # Derivative: 1 if x > 0, else 0
        return (x > 0).astype(float)


class Linear(ActivationFunction):
    """
    Linear activation: f(x) = x
    Use: Regression output layer
    """
    
    @staticmethod
    def forward(x):
        return x
    
    @staticmethod
    def backward(x):
        return np.ones_like(x)


# Activation function factory
ACTIVATION_FUNCTIONS = {
    'sigmoid': Sigmoid,
    'tanh': Tanh,
    'relu': ReLU,
    'linear': Linear
}

def get_activation(name):
    """Get activation function by name"""
    return ACTIVATION_FUNCTIONS.get(name.lower(), Sigmoid)
