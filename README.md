# Multi-Layer Perceptron GUI Visualizer

Interactive Python application for training and visualizing Multi-Layer Perceptrons (MLPs).

## Features

- **Multiple Datasets**: XOR, AND, OR, Concentric Circles
- **Configurable Architecture**: Customize hidden layers and neurons
- **Real-Time Visualization**: Decision boundaries, loss/accuracy curves
- **Interactive Training**: Start/stop training, adjust parameters
- **Multiple Activations**: Sigmoid, Tanh, ReLU

## Installation

pip install numpy matplotlib



## Configuration

1. **Select Dataset**: Choose from predefined datasets
2. **Configure Network**: Set hidden layer sizes (e.g., "4" or "4,3")
3. **Set Parameters**: Learning rate (0.01-1.0), epochs (1000-10000)
4. **Choose Activation**: Sigmoid, Tanh, or ReLU for hidden layers
5. **Train**: Click "Train Network" to start

## Architecture Examples

- **XOR Problem**: [2, 4, 1] with Tanh activation
- **Complex Problem**: [2, 8, 4, 1] for deeper learning
- **Fast Training**: [2, 6, 1] with ReLU activation

## Tips

- Start with learning rate 0.5 for XOR
- Use Tanh for hidden layers (zero-centered)
- Increase hidden neurons for complex boundaries
- Monitor loss curve for convergence

## License

MIT License



Dataset: XOR
Architecture: 4 (hidden neurons)
Learning Rate: 0.5
Epochs: 5000
Activation: tanh
Expected: ~100% accuracy, clear boundary


Dataset: Circles
Architecture: 8,4 (two hidden layers)
Learning Rate: 0.1
Epochs: 10000
Activation: relu
Expected: Circular decision boundary


Try same configuration with:
- sigmoid (slower, may get stuck)
- tanh (better, zero-centered)
- relu (fastest convergence)



Understanding the Visualizations
Decision Boundary (Top-Left)

Blue region: Classified as Class 0

Red region: Classified as Class 1

Black line: Decision boundary (0.5 threshold)

Points: Training data

Training Loss (Top-Right)

Should decrease over time

Plateau indicates convergence

Oscillation suggests high learning rate

Training Accuracy (Bottom-Left)

Should increase toward 1.0

Indicates classification performance

100% = perfect classification

Network Architecture (Bottom-Right)

Visual representation of layer structure

Blue: Input layer

Green: Hidden layers

Red: Output layer