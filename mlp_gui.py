"""
Multi-Layer Perceptron GUI Visualizer with Momentum Support
Interactive application for training and visualizing MLPs
"""
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
from mlp_core import MultiLayerPerceptron
from datasets import DATASET_FUNCTIONS
import threading


class MLPVisualizer:
    """
    Interactive MLP Training and Visualization Application with Momentum
    """
    
    def __init__(self, root):
        self.root = root
        self.root.title("Multi-Layer Perceptron Visualizer (with Momentum)")
        self.root.geometry("1400x900")
        
        # Initialize variables
        self.mlp = None
        self.X_train = None
        self.Y_train = None
        self.is_training = False
        self.training_thread = None
        
        # Configuration variables
        self.dataset_var = tk.StringVar(value='XOR')
        self.hidden_layers_var = tk.StringVar(value='4')
        self.learning_rate_var = tk.StringVar(value='0.5')
        self.momentum_var = tk.StringVar(value='0.9')  # NEW: Momentum variable
        self.epochs_var = tk.StringVar(value='5000')
        self.activation_var = tk.StringVar(value='tanh')
        
        # Setup GUI
        self.setup_gui()
        
        # Load initial dataset
        self.load_dataset()
    
    def setup_gui(self):
        """Create the complete GUI layout"""
        
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=3)
        main_frame.rowconfigure(0, weight=1)
        
        # Left panel: Controls
        self.setup_control_panel(main_frame)
        
        # Right panel: Visualizations
        self.setup_visualization_panel(main_frame)
        
        # Bottom: Status bar
        self.setup_status_bar(main_frame)
    
    def setup_control_panel(self, parent):
        """Create control panel with configuration options"""
        
        control_frame = ttk.Frame(parent, padding="5")
        control_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5)
        
        # Title
        title_label = ttk.Label(control_frame, text="MLP Configuration", 
                               font=("Arial", 14, "bold"))
        title_label.pack(pady=10)
        
        # Dataset Selection
        dataset_frame = ttk.LabelFrame(control_frame, text="Dataset", padding="10")
        dataset_frame.pack(fill=tk.X, pady=5)
        
        for dataset_name in DATASET_FUNCTIONS.keys():
            ttk.Radiobutton(dataset_frame, text=dataset_name, 
                          variable=self.dataset_var, value=dataset_name,
                          command=self.load_dataset).pack(anchor=tk.W)
        
        # Network Architecture
        arch_frame = ttk.LabelFrame(control_frame, text="Network Architecture", padding="10")
        arch_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(arch_frame, text="Input: 2 (fixed)").pack(anchor=tk.W)
        
        ttk.Label(arch_frame, text="Hidden Layer Neurons:").pack(anchor=tk.W, pady=(5,0))
        ttk.Entry(arch_frame, textvariable=self.hidden_layers_var, width=20).pack(fill=tk.X)
        ttk.Label(arch_frame, text="(e.g., '4' or '4,3' for multiple layers)", 
                 font=("Arial", 8)).pack(anchor=tk.W)
        
        ttk.Label(arch_frame, text="Output: 1 (fixed)").pack(anchor=tk.W, pady=(5,0))
        
        ttk.Label(arch_frame, text="Activation Function:").pack(anchor=tk.W, pady=(10,0))
        activations = ['sigmoid', 'tanh', 'relu']
        for act in activations:
            ttk.Radiobutton(arch_frame, text=act.capitalize(), 
                          variable=self.activation_var, value=act).pack(anchor=tk.W)
        
        # Training Parameters (with Momentum)
        training_frame = ttk.LabelFrame(control_frame, text="Training Parameters", padding="10")
        training_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(training_frame, text="Learning Rate:").pack(anchor=tk.W)
        ttk.Entry(training_frame, textvariable=self.learning_rate_var, width=20).pack(fill=tk.X)
        
        # NEW: Momentum parameter
        ttk.Label(training_frame, text="Momentum:").pack(anchor=tk.W, pady=(5,0))
        momentum_frame = ttk.Frame(training_frame)
        momentum_frame.pack(fill=tk.X)
        ttk.Entry(momentum_frame, textvariable=self.momentum_var, width=20).pack(side=tk.LEFT)
        ttk.Label(momentum_frame, text="(0.0-1.0)", font=("Arial", 8)).pack(side=tk.LEFT, padx=5)
        
        ttk.Label(training_frame, text="Epochs:").pack(anchor=tk.W, pady=(5,0))
        ttk.Entry(training_frame, textvariable=self.epochs_var, width=20).pack(fill=tk.X)
        
        # Info about momentum
        info_label = ttk.Label(training_frame, 
                              text="💡 Momentum helps accelerate\ntraining and smooth updates", 
                              font=("Arial", 8), foreground="blue")
        info_label.pack(anchor=tk.W, pady=(5,0))
        
        # Control Buttons
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        self.train_button = ttk.Button(button_frame, text="Train Network", 
                                       command=self.start_training)
        self.train_button.pack(fill=tk.X, pady=2)
        
        self.stop_button = ttk.Button(button_frame, text="Stop Training", 
                                     command=self.stop_training, state=tk.DISABLED)
        self.stop_button.pack(fill=tk.X, pady=2)
        
        ttk.Button(button_frame, text="Reset Network", 
                  command=self.reset_network).pack(fill=tk.X, pady=2)
        
        ttk.Button(button_frame, text="Load Dataset", 
                  command=self.load_dataset).pack(fill=tk.X, pady=2)
        
        # Architecture Display
        arch_display_frame = ttk.LabelFrame(control_frame, text="Current Architecture", padding="10")
        arch_display_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.arch_text = tk.Text(arch_display_frame, height=10, width=30, 
                                font=("Courier", 9), state=tk.DISABLED)
        self.arch_text.pack(fill=tk.BOTH, expand=True)
    
    def setup_visualization_panel(self, parent):
        """Create visualization panel with plots"""
        
        viz_frame = ttk.Frame(parent, padding="5")
        viz_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5)
        
        # Create figure with subplots
        self.fig = Figure(figsize=(12, 8), dpi=100)
        
        # Decision boundary plot
        self.ax_decision = self.fig.add_subplot(2, 2, 1)
        self.ax_decision.set_title("Decision Boundary", fontsize=12, weight='bold')
        
        # Loss curve plot
        self.ax_loss = self.fig.add_subplot(2, 2, 2)
        self.ax_loss.set_title("Training Loss", fontsize=12, weight='bold')
        self.ax_loss.set_xlabel("Epoch")
        self.ax_loss.set_ylabel("Loss")
        
        # Accuracy curve plot
        self.ax_accuracy = self.fig.add_subplot(2, 2, 3)
        self.ax_accuracy.set_title("Training Accuracy", fontsize=12, weight='bold')
        self.ax_accuracy.set_xlabel("Epoch")
        self.ax_accuracy.set_ylabel("Accuracy")
        
        # Network architecture diagram
        self.ax_network = self.fig.add_subplot(2, 2, 4)
        self.ax_network.set_title("Network Architecture", fontsize=12, weight='bold')
        self.ax_network.axis('off')
        
        self.fig.tight_layout(pad=3.0)
        
        # Embed in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=viz_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def setup_status_bar(self, parent):
        """Create status bar at bottom"""
        
        status_frame = ttk.Frame(parent)
        status_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        self.status_label = ttk.Label(status_frame, text="Ready - Momentum Enabled ✓", 
                                     relief=tk.SUNKEN, anchor=tk.W)
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        self.progress = ttk.Progressbar(status_frame, mode='indeterminate')
        self.progress.pack(side=tk.RIGHT, padx=5)
    
    def load_dataset(self):
        """Load selected dataset"""
        
        dataset_name = self.dataset_var.get()
        generate_func = DATASET_FUNCTIONS[dataset_name]
        
        self.X_train, self.Y_train = generate_func(n_samples=200)
        
        self.update_status(f"Loaded {dataset_name} dataset with {self.X_train.shape[1]} samples")
        
        # Reset network
        self.mlp = None
        self.update_architecture_display()
        
        # Plot dataset
        self.plot_dataset()
    
    def initialize_network(self):
        """Create MLP with current configuration including momentum"""
        
        try:
            # Parse hidden layers
            hidden_str = self.hidden_layers_var.get().strip()
            if ',' in hidden_str:
                hidden_layers = [int(x.strip()) for x in hidden_str.split(',')]
            else:
                hidden_layers = [int(hidden_str)]
            
            # Build architecture: [input, hidden..., output]
            layer_sizes = [2] + hidden_layers + [1]
            
            # Get parameters
            learning_rate = float(self.learning_rate_var.get())
            momentum = float(self.momentum_var.get())
            activation = self.activation_var.get()
            
            # Validate momentum
            if not 0.0 <= momentum <= 1.0:
                raise ValueError("Momentum must be between 0.0 and 1.0")
            
            # Create activations list (hidden: chosen activation, output: sigmoid)
            activations = [activation] * len(hidden_layers) + ['sigmoid']
            
            # Initialize MLP with momentum
            self.mlp = MultiLayerPerceptron(
                layer_sizes=layer_sizes,
                activations=activations,
                learning_rate=learning_rate,
                momentum=momentum  # Pass momentum parameter
            )
            
            self.update_architecture_display()
            self.plot_network_architecture()
            self.update_status(f"Initialized network: {layer_sizes} (momentum={momentum})")
            
            return True
            
        except Exception as e:
            messagebox.showerror("Configuration Error", f"Invalid configuration:\n{str(e)}")
            return False
    
    def start_training(self):
        """Start training in separate thread"""
        
        if self.is_training:
            return
        
        # Initialize network if not exists
        if self.mlp is None:
            if not self.initialize_network():
                return
        
        # Validate epochs
        try:
            epochs = int(self.epochs_var.get())
            if epochs <= 0:
                raise ValueError("Epochs must be positive")
        except:
            messagebox.showerror("Error", "Invalid number of epochs")
            return
        
        # Start training
        self.is_training = True
        self.train_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self.progress.start()
        
        # Run training in separate thread
        self.training_thread = threading.Thread(
            target=self.train_network, 
            args=(epochs,),
            daemon=True
        )
        self.training_thread.start()
        
        # Monitor training
        self.monitor_training()
    
    def train_network(self, epochs):
        """Training loop (runs in separate thread)"""
        
        update_interval = max(1, epochs // 100)  # Update display 100 times
        
        for epoch in range(epochs):
            if not self.is_training:
                break
            
            # Training step (with momentum automatically applied)
            loss = self.mlp.train_step(self.X_train, self.Y_train)
            
            # Calculate accuracy
            Y_pred = self.mlp.forward(self.X_train)
            predictions = (Y_pred > 0.5).astype(int)
            accuracy = np.mean(predictions == self.Y_train)
            
            # Store history
            self.mlp.loss_history.append(loss)
            self.mlp.accuracy_history.append(accuracy)
            
            # Update display periodically
            if epoch % update_interval == 0 or epoch == epochs - 1:
                self.root.after(0, self.update_training_display, epoch, epochs, loss, accuracy)
        
        # Training complete
        self.root.after(0, self.training_complete)
    
    def monitor_training(self):
        """Monitor training thread"""
        
        if self.training_thread and self.training_thread.is_alive():
            self.root.after(100, self.monitor_training)
    
    def update_training_display(self, epoch, total_epochs, loss, accuracy):
        """Update visualizations during training"""
        
        momentum_str = f"(momentum={self.mlp.momentum})"
        self.update_status(
            f"Training {momentum_str}: Epoch {epoch}/{total_epochs} - Loss: {loss:.4f} - Accuracy: {accuracy:.4f}"
        )
        
        # Update plots
        self.plot_loss_curve()
        self.plot_accuracy_curve()
        self.plot_decision_boundary()
        
        self.canvas.draw()
    
    def training_complete(self):
        """Handle training completion"""
        
        self.is_training = False
        self.train_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.progress.stop()
        
        final_accuracy = self.mlp.accuracy_history[-1] if self.mlp.accuracy_history else 0
        self.update_status(
            f"Training complete! Final accuracy: {final_accuracy:.4f} (with momentum={self.mlp.momentum})"
        )
    
    def stop_training(self):
        """Stop training process"""
        
        self.is_training = False
        self.update_status("Training stopped by user")
    
    def reset_network(self):
        """Reset network and training history"""
        
        self.mlp = None
        self.update_architecture_display()
        self.clear_plots()
        self.update_status("Network reset - Ready for training")
    
    def plot_dataset(self):
        """Plot training dataset"""
        
        self.ax_decision.clear()
        
        # Separate classes
        X_class0 = self.X_train[:, self.Y_train[0] == 0]
        X_class1 = self.X_train[:, self.Y_train[0] == 1]
        
        # Plot points
        self.ax_decision.scatter(X_class0[0], X_class0[1], c='blue', 
                                label='Class 0', s=50, alpha=0.6, edgecolors='navy')
        self.ax_decision.scatter(X_class1[0], X_class1[1], c='red', 
                                label='Class 1', s=50, alpha=0.6, edgecolors='darkred')
        
        self.ax_decision.set_xlabel('x₁')
        self.ax_decision.set_ylabel('x₂')
        self.ax_decision.set_title('Training Dataset')
        self.ax_decision.legend()
        self.ax_decision.grid(True, alpha=0.3)
        
        self.canvas.draw()
    
    def plot_decision_boundary(self):
        """Plot decision boundary learned by network"""
        
        if self.mlp is None:
            return
        
        self.ax_decision.clear()
        
        # Create mesh grid
        x_min, x_max = self.X_train[0].min() - 0.5, self.X_train[0].max() + 0.5
        y_min, y_max = self.X_train[1].min() - 0.5, self.X_train[1].max() + 0.5
        h = 0.02
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                            np.arange(y_min, y_max, h))
        
        # Predict on mesh
        grid_points = np.c_[xx.ravel(), yy.ravel()].T
        Z = self.mlp.forward(grid_points)
        Z = Z.reshape(xx.shape)
        
        # Plot contour
        self.ax_decision.contourf(xx, yy, Z, levels=20, cmap='RdBu', alpha=0.6)
        self.ax_decision.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2)
        
        # Plot training points
        X_class0 = self.X_train[:, self.Y_train[0] == 0]
        X_class1 = self.X_train[:, self.Y_train[0] == 1]
        
        self.ax_decision.scatter(X_class0[0], X_class0[1], c='blue', 
                                label='Class 0', s=50, edgecolors='navy', linewidths=1.5)
        self.ax_decision.scatter(X_class1[0], X_class1[1], c='red', 
                                label='Class 1', s=50, edgecolors='darkred', linewidths=1.5)
        
        self.ax_decision.set_xlabel('x₁')
        self.ax_decision.set_ylabel('x₂')
        self.ax_decision.set_title(f'Decision Boundary (momentum={self.mlp.momentum})')
        self.ax_decision.legend()
        self.ax_decision.grid(True, alpha=0.3)
    
    def plot_loss_curve(self):
        """Plot training loss over epochs"""
        
        if self.mlp is None or not self.mlp.loss_history:
            return
        
        self.ax_loss.clear()
        self.ax_loss.plot(self.mlp.loss_history, 'b-', linewidth=2, label='Loss')
        self.ax_loss.set_xlabel('Epoch')
        self.ax_loss.set_ylabel('Loss')
        self.ax_loss.set_title(f'Training Loss (momentum={self.mlp.momentum})')
        self.ax_loss.legend()
        self.ax_loss.grid(True, alpha=0.3)
    
    def plot_accuracy_curve(self):
        """Plot training accuracy over epochs"""
        
        if self.mlp is None or not self.mlp.accuracy_history:
            return
        
        self.ax_accuracy.clear()
        self.ax_accuracy.plot(self.mlp.accuracy_history, 'g-', linewidth=2, label='Accuracy')
        self.ax_accuracy.set_xlabel('Epoch')
        self.ax_accuracy.set_ylabel('Accuracy')
        self.ax_accuracy.set_title(f'Training Accuracy (momentum={self.mlp.momentum})')
        self.ax_accuracy.set_ylim([0, 1.05])
        self.ax_accuracy.legend()
        self.ax_accuracy.grid(True, alpha=0.3)
    
    def plot_network_architecture(self):
        """Draw network architecture diagram"""
        
        if self.mlp is None:
            return
        
        self.ax_network.clear()
        self.ax_network.axis('off')
        
        layer_sizes = self.mlp.layer_sizes
        n_layers = len(layer_sizes)
        
        # Calculate positions
        max_neurons = max(layer_sizes)
        layer_spacing = 1.0 / (n_layers + 1)
        
        # Draw neurons
        for i, size in enumerate(layer_sizes):
            x = (i + 1) * layer_spacing
            neuron_spacing = 0.8 / (size + 1)
            
            for j in range(size):
                y = (j + 1) * neuron_spacing
                
                # Color based on layer type
                if i == 0:
                    color = 'lightblue'
                    label = 'Input'
                elif i == n_layers - 1:
                    color = 'lightcoral'
                    label = 'Output'
                else:
                    color = 'lightgreen'
                    label = 'Hidden'
                
                circle = plt.Circle((x, y), 0.03, color=color, ec='black', linewidth=2)
                self.ax_network.add_patch(circle)
                
                # Add labels for first layer
                if j == 0 and i < n_layers:
                    self.ax_network.text(x, 0.05, f"{label}\n({size})", 
                                        ha='center', va='top', fontsize=9, weight='bold')
            
            # Draw connections
            if i < n_layers - 1:
                next_size = layer_sizes[i + 1]
                next_spacing = 0.8 / (next_size + 1)
                
                for j in range(size):
                    y1 = (j + 1) * neuron_spacing
                    for k in range(next_size):
                        y2 = (k + 1) * next_spacing
                        self.ax_network.plot([x, (i + 2) * layer_spacing], 
                                           [y1, y2], 'k-', alpha=0.3, linewidth=0.5)
        
        self.ax_network.set_xlim(0, 1)
        self.ax_network.set_ylim(0, 1)
        self.ax_network.set_title(f'Network Architecture\n(LR={self.mlp.learning_rate}, Momentum={self.mlp.momentum})')
    
    def clear_plots(self):
        """Clear all plots"""
        
        self.ax_decision.clear()
        self.ax_loss.clear()
        self.ax_accuracy.clear()
        self.ax_network.clear()
        self.ax_network.axis('off')
        
        self.plot_dataset()
        self.canvas.draw()
    
    def update_architecture_display(self):
        """Update architecture text display"""
        
        self.arch_text.config(state=tk.NORMAL)
        self.arch_text.delete(1.0, tk.END)
        
        if self.mlp:
            self.arch_text.insert(tk.END, self.mlp.get_architecture_summary())
            
            total_params = sum(
                layer.weights.size + layer.biases.size 
                for layer in self.mlp.layers
            )
            self.arch_text.insert(tk.END, f"\n\nTotal Parameters: {total_params}")
        else:
            self.arch_text.insert(tk.END, "No network initialized\n\n")
            self.arch_text.insert(tk.END, "Momentum will be applied\nto all weight updates\nfor faster convergence.")
        
        self.arch_text.config(state=tk.DISABLED)
    
    def update_status(self, message):
        """Update status bar message"""
        self.status_label.config(text=message)


def main():
    """Main entry point"""
    root = tk.Tk()
    app = MLPVisualizer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
