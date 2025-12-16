"""
Dataset Generation Utilities
Provides classic datasets for testing MLPs
"""
import numpy as np


def generate_xor(n_samples=100):
    """
    Generate XOR dataset - classic non-linearly separable problem
    
    Returns:
        X: Input data (2 × n_samples)
        Y: Labels (1 × n_samples)
    """
    # Generate points around XOR corners
    samples_per_class = n_samples // 4
    
    # Class 1: (0,0) and (1,1) regions
    X1_class1 = np.random.randn(2, samples_per_class) * 0.2 + np.array([[0], [0]])
    X2_class1 = np.random.randn(2, samples_per_class) * 0.2 + np.array([[1], [1]])
    X_class1 = np.hstack([X1_class1, X2_class1])
    Y_class1 = np.zeros((1, samples_per_class * 2))
    
    # Class 2: (0,1) and (1,0) regions
    X1_class2 = np.random.randn(2, samples_per_class) * 0.2 + np.array([[0], [1]])
    X2_class2 = np.random.randn(2, samples_per_class) * 0.2 + np.array([[1], [0]])
    X_class2 = np.hstack([X1_class2, X2_class2])
    Y_class2 = np.ones((1, samples_per_class * 2))
    
    # Combine and shuffle
    X = np.hstack([X_class1, X_class2])
    Y = np.hstack([Y_class1, Y_class2])
    
    indices = np.random.permutation(X.shape[1])
    X = X[:, indices]
    Y = Y[:, indices]
    
    return X, Y


def generate_and(n_samples=100):
    """Generate AND gate dataset"""
    samples_per_point = n_samples // 4
    
    # AND truth table: (0,0)→0, (0,1)→0, (1,0)→0, (1,1)→1
    X = np.hstack([
        np.random.randn(2, samples_per_point) * 0.1 + np.array([[0], [0]]),
        np.random.randn(2, samples_per_point) * 0.1 + np.array([[0], [1]]),
        np.random.randn(2, samples_per_point) * 0.1 + np.array([[1], [0]]),
        np.random.randn(2, samples_per_point) * 0.1 + np.array([[1], [1]])
    ])
    
    Y = np.hstack([
        np.zeros((1, samples_per_point)),
        np.zeros((1, samples_per_point)),
        np.zeros((1, samples_per_point)),
        np.ones((1, samples_per_point))
    ])
    
    return X, Y


def generate_or(n_samples=100):
    """Generate OR gate dataset"""
    samples_per_point = n_samples // 4
    
    # OR truth table: (0,0)→0, (0,1)→1, (1,0)→1, (1,1)→1
    X = np.hstack([
        np.random.randn(2, samples_per_point) * 0.1 + np.array([[0], [0]]),
        np.random.randn(2, samples_per_point) * 0.1 + np.array([[0], [1]]),
        np.random.randn(2, samples_per_point) * 0.1 + np.array([[1], [0]]),
        np.random.randn(2, samples_per_point) * 0.1 + np.array([[1], [1]])
    ])
    
    Y = np.hstack([
        np.zeros((1, samples_per_point)),
        np.ones((1, samples_per_point)),
        np.ones((1, samples_per_point)),
        np.ones((1, samples_per_point))
    ])
    
    return X, Y


def generate_circles(n_samples=200, noise=0.1):
    """
    Generate concentric circles dataset
    Inner circle is class 0, outer circle is class 1
    """
    samples_per_class = n_samples // 2
    
    # Inner circle (class 0)
    angles_inner = np.random.uniform(0, 2*np.pi, samples_per_class)
    radius_inner = 0.5 + np.random.randn(samples_per_class) * noise
    X_inner = np.vstack([
        radius_inner * np.cos(angles_inner),
        radius_inner * np.sin(angles_inner)
    ])
    Y_inner = np.zeros((1, samples_per_class))
    
    # Outer circle (class 1)
    angles_outer = np.random.uniform(0, 2*np.pi, samples_per_class)
    radius_outer = 1.0 + np.random.randn(samples_per_class) * noise
    X_outer = np.vstack([
        radius_outer * np.cos(angles_outer),
        radius_outer * np.sin(angles_outer)
    ])
    Y_outer = np.ones((1, samples_per_class))
    
    # Combine
    X = np.hstack([X_inner, X_outer])
    Y = np.hstack([Y_inner, Y_outer])
    
    return X, Y


DATASET_FUNCTIONS = {
    'XOR': generate_xor,
    'AND': generate_and,
    'OR': generate_or,
    'Circles': generate_circles
}
