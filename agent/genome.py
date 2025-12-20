import numpy as np
from .mlp import MLP


class Genome:
    """Genome representation for neural network weights."""

    def __init__(self, weights=None, layer_sizes=[15, 16, 16, 4]):
        """
        Create genome from weights or None.

        Args:
            weights: 1D numpy array of weights, or None for uninitialized
            layer_sizes: Network architecture
        """
        self.layer_sizes = layer_sizes
        self.weights = weights

    @classmethod
    def random(cls, layer_sizes, rng=None) -> 'Genome':
        """
        Create genome with random initialization using Xavier initialization.

        Args:
            layer_sizes: Network architecture
            rng: Random number generator (if None, creates new one)

        Returns:
            New Genome with random weights
        """
        if rng is None:
            rng = np.random.default_rng()

        total_weights = MLP.calculate_weight_count(layer_sizes)
        weights = np.zeros(total_weights)

        idx = 0
        for i in range(len(layer_sizes) - 1):
            in_size = layer_sizes[i]
            out_size = layer_sizes[i + 1]

            # Xavier initialization: weights ~ N(0, sqrt(2/fan_in))
            std = np.sqrt(2.0 / in_size)

            # Weight matrix
            W_size = in_size * out_size
            weights[idx:idx + W_size] = rng.normal(0, std, W_size)
            idx += W_size

            # Bias (initialized to zero)
            b_size = out_size
            weights[idx:idx + b_size] = 0
            idx += b_size

        return cls(weights, layer_sizes)

    def to_mlp(self) -> MLP:
        """
        Create MLP from this genome.

        Returns:
            MLP with weights set from this genome
        """
        mlp = MLP(self.layer_sizes)
        if self.weights is not None:
            mlp.set_weights(self.weights)
        return mlp

    def copy(self) -> 'Genome':
        """
        Create deep copy of this genome.

        Returns:
            New Genome with copied weights
        """
        weights_copy = self.weights.copy() if self.weights is not None else None
        return Genome(weights_copy, self.layer_sizes.copy())

    def to_dict(self) -> dict:
        """
        Serialize genome to dictionary for JSON.

        Returns:
            Dictionary with weights as list and layer_sizes
        """
        return {
            'weights': self.weights.tolist() if self.weights is not None else None,
            'layer_sizes': self.layer_sizes
        }

    @classmethod
    def from_dict(cls, data) -> 'Genome':
        """
        Deserialize genome from dictionary.

        Args:
            data: Dictionary with 'weights' and 'layer_sizes' keys

        Returns:
            New Genome from dictionary data
        """
        weights = np.array(data['weights']) if data['weights'] is not None else None
        return cls(weights, data['layer_sizes'])

    def __len__(self) -> int:
        """
        Get number of weights in genome.

        Returns:
            Number of weights
        """
        return len(self.weights) if self.weights is not None else 0
