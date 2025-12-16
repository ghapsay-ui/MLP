"""
Test script to verify momentum implementation
"""
import numpy as np
from mlp_core import MultiLayerPerceptron
from datasets import generate_xor

# Generate XOR dataset
X, Y = generate_xor(n_samples=100)

print("=" * 60)
print("Testing MLP with Different Momentum Values")
print("=" * 60)

# Test without momentum (momentum=0.0)
print("\n1. Training WITHOUT Momentum (momentum=0.0)")
print("-" * 60)
mlp_no_momentum = MultiLayerPerceptron(
    layer_sizes=[2, 4, 1],
    activations=['tanh', 'sigmoid'],
    learning_rate=0.5,
    momentum=0.0
)
mlp_no_momentum.train(X, Y, epochs=1000, verbose=False)
final_loss_no_momentum = mlp_no_momentum.loss_history[-1]
final_acc_no_momentum = mlp_no_momentum.accuracy_history[-1]
print(f"Final Loss: {final_loss_no_momentum:.4f}")
print(f"Final Accuracy: {final_acc_no_momentum:.4f}")

# Test with standard momentum (momentum=0.9)
print("\n2. Training WITH Momentum (momentum=0.9)")
print("-" * 60)
mlp_with_momentum = MultiLayerPerceptron(
    layer_sizes=[2, 4, 1],
    activations=['tanh', 'sigmoid'],
    learning_rate=0.5,
    momentum=0.9
)
mlp_with_momentum.train(X, Y, epochs=1000, verbose=False)
final_loss_with_momentum = mlp_with_momentum.loss_history[-1]
final_acc_with_momentum = mlp_with_momentum.accuracy_history[-1]
print(f"Final Loss: {final_loss_with_momentum:.4f}")
print(f"Final Accuracy: {final_acc_with_momentum:.4f}")

# Test with high momentum (momentum=0.99)
print("\n3. Training WITH High Momentum (momentum=0.99)")
print("-" * 60)
mlp_high_momentum = MultiLayerPerceptron(
    layer_sizes=[2, 4, 1],
    activations=['tanh', 'sigmoid'],
    learning_rate=0.5,
    momentum=0.99
)
mlp_high_momentum.train(X, Y, epochs=1000, verbose=False)
final_loss_high = mlp_high_momentum.loss_history[-1]
final_acc_high = mlp_high_momentum.accuracy_history[-1]
print(f"Final Loss: {final_loss_high:.4f}")
print(f"Final Accuracy: {final_acc_high:.4f}")

# Summary
print("\n" + "=" * 60)
print("SUMMARY: Impact of Momentum")
print("=" * 60)
print(f"No Momentum (0.0):    Loss={final_loss_no_momentum:.4f}, Acc={final_acc_no_momentum:.4f}")
print(f"Standard (0.9):       Loss={final_loss_with_momentum:.4f}, Acc={final_acc_with_momentum:.4f}")
print(f"High Momentum (0.99): Loss={final_loss_high:.4f}, Acc={final_acc_high:.4f}")
print("\n✓ Momentum typically provides:")
print("  • Faster convergence")
print("  • Smoother training curves")
print("  • Better escape from local minima")
print("=" * 60)
