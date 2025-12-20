import numpy as np


class MLP:
    """Lightweight Multi-Layer Perceptron using only NumPy."""

    def __init__(self, layer_sizes=[15, 16, 16, 4]):
        """
        Initialize MLP with given architecture.

        Args:
            layer_sizes: List of layer sizes [input_size, hidden1, hidden2, ..., output_size]
        """
        self.layer_sizes = layer_sizes
        self.weights = []

        # Initialize weights as list of (W, b) tuples for each layer
        for i in range(len(layer_sizes) - 1):
            in_size = layer_sizes[i]
            out_size = layer_sizes[i + 1]

            # Initialize with zeros (will be set via set_weights)
            W = np.zeros((in_size, out_size))
            b = np.zeros(out_size)
            self.weights.append((W, b))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass through the network.

        Args:
            x: Input array of shape (input_size,)

        Returns:
            Output logits of shape (output_size,)
        """
        activation = x

        # Pass through all layers
        for i, (W, b) in enumerate(self.weights):
            # Linear transformation
            activation = activation @ W + b

            # Apply ReLU to hidden layers (not output layer)
            if i < len(self.weights) - 1:
                activation = np.maximum(0, activation)

        return activation

    def get_action(self, x: np.ndarray, current_direction: int) -> int:
        """
        Get action with reverse direction masked.

        Args:
            x: Input array of shape (input_size,)
            current_direction: Current direction (0=UP, 1=RIGHT, 2=DOWN, 3=LEFT)

        Returns:
            Action index (0-3)
        """
        logits = self.forward(x)

        # Mask reverse direction
        reverse = (current_direction + 2) % 4
        logits[reverse] = float('-inf')

        return np.argmax(logits)

    def get_weights(self) -> np.ndarray:
        """
        Flatten all weights into 1D array.

        Returns:
            1D array of all weights
        """
        flat_weights = []

        for W, b in self.weights:
            flat_weights.append(W.flatten())
            flat_weights.append(b.flatten())

        return np.concatenate(flat_weights)

    def set_weights(self, weights: np.ndarray):
        """
        Set weights from flattened array.

        Args:
            weights: 1D array of all weights
        """
        idx = 0

        for i, (W, b) in enumerate(self.weights):
            # Get weight matrix size
            W_size = W.size
            W_new = weights[idx:idx + W_size].reshape(W.shape)
            idx += W_size

            # Get bias vector size
            b_size = b.size
            b_new = weights[idx:idx + b_size]
            idx += b_size

            # Update weights
            self.weights[i] = (W_new, b_new)

    def get_weight_count(self) -> int:
        """
        Get total number of weights.

        Returns:
            Total number of weights in the network
        """
        return self.calculate_weight_count(self.layer_sizes)

    @staticmethod
    def calculate_weight_count(layer_sizes) -> int:
        """
        Calculate total weight count for given architecture.

        Args:
            layer_sizes: List of layer sizes

        Returns:
            Total number of weights
        """
        count = 0
        for i in range(len(layer_sizes) - 1):
            in_size = layer_sizes[i]
            out_size = layer_sizes[i + 1]
            # W matrix: in_size * out_size, bias: out_size
            count += in_size * out_size + out_size
        return count
