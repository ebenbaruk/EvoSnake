"""Tests for the neural network agent."""

import pytest
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.mlp import MLP
from agent.genome import Genome


class TestMLP:
    """Tests for the MLP neural network."""

    def test_forward_output_shape(self):
        """Forward pass should return correct shape."""
        mlp = MLP([15, 16, 16, 4])
        x = np.random.randn(15)
        output = mlp.forward(x)

        assert output.shape == (4,)

    def test_forward_deterministic(self):
        """Same input should produce same output."""
        mlp = MLP([15, 16, 16, 4])
        mlp.set_weights(np.random.randn(596))

        x = np.random.randn(15)
        output1 = mlp.forward(x)
        output2 = mlp.forward(x)

        np.testing.assert_array_equal(output1, output2)

    def test_weight_count(self):
        """Weight count should match architecture."""
        # [15, 16, 16, 4]: 15*16+16 + 16*16+16 + 16*4+4 = 256 + 272 + 68 = 596
        mlp = MLP([15, 16, 16, 4])
        assert mlp.get_weight_count() == 596

        # Test with different architecture
        mlp2 = MLP([10, 20, 5])
        # 10*20+20 + 20*5+5 = 220 + 105 = 325
        assert mlp2.get_weight_count() == 325

    def test_calculate_weight_count_static(self):
        """Static weight count calculation should be correct."""
        assert MLP.calculate_weight_count([15, 16, 16, 4]) == 596
        assert MLP.calculate_weight_count([10, 20, 5]) == 325
        assert MLP.calculate_weight_count([5, 10]) == 60  # 5*10+10

    def test_get_set_weights_roundtrip(self):
        """Getting and setting weights should roundtrip correctly."""
        mlp = MLP([15, 16, 16, 4])
        original_weights = np.random.randn(596)

        mlp.set_weights(original_weights)
        retrieved_weights = mlp.get_weights()

        np.testing.assert_array_almost_equal(original_weights, retrieved_weights)

    def test_relu_activation(self):
        """Hidden layers should use ReLU activation."""
        mlp = MLP([2, 3, 2])

        # Set weights to produce negative values in hidden layer
        weights = np.array([
            -1, -1, -1,  # W1 (2x3)
            -1, -1, -1,
            0, 0, 0,      # b1
            1, 1,         # W2 (3x2)
            1, 1,
            1, 1,
            0, 0          # b2
        ])
        mlp.set_weights(weights)

        x = np.array([1, 1])
        output = mlp.forward(x)

        # Hidden layer should have all zeros due to ReLU
        # So output should be just biases
        np.testing.assert_array_equal(output, [0, 0])

    def test_reverse_direction_masking(self):
        """get_action should never return reverse direction."""
        mlp = MLP([15, 16, 16, 4])
        mlp.set_weights(np.random.randn(596))

        x = np.random.randn(15)

        # Test all directions
        for direction in range(4):
            reverse = (direction + 2) % 4
            action = mlp.get_action(x, direction)
            assert action != reverse, f"Direction {direction}: action {action} should not be reverse {reverse}"

    def test_reverse_masking_forced(self):
        """Even if reverse has highest logit, it should be masked."""
        mlp = MLP([15, 16, 16, 4])

        # Create weights that make reverse direction have highest output
        # We'll set all weights to zero except biases
        weights = np.zeros(596)
        # Set bias for action 2 (DOWN) to be highest
        # Bias positions: after all weight matrices
        # Layer 1: 15*16=240 weights, then 16 biases (240-255)
        # Layer 2: 16*16=256 weights, then 16 biases (512-527)
        # Layer 3: 16*4=64 weights, then 4 biases (592-595)

        weights[592:596] = [0, 0, 100, 0]  # Action 2 (DOWN) has highest bias
        mlp.set_weights(weights)

        x = np.zeros(15)

        # If facing UP (0), reverse is DOWN (2)
        # Even though DOWN has highest logit, it should be masked
        action = mlp.get_action(x, 0)  # Facing UP
        assert action != 2  # Should not be DOWN


class TestGenome:
    """Tests for the Genome class."""

    def test_random_initialization_shape(self):
        """Random genome should have correct number of weights."""
        genome = Genome.random([15, 16, 16, 4])
        assert len(genome) == 596

    def test_random_initialization_distribution(self):
        """Random weights should follow Xavier initialization."""
        rng = np.random.RandomState(42)
        genome = Genome.random([15, 16, 16, 4], rng)

        # Xavier for first layer: std = sqrt(2/15) ≈ 0.365
        expected_std = np.sqrt(2.0 / 15)

        # First 240 weights are W1
        w1 = genome.weights[:240]

        # Should be approximately normally distributed with correct std
        assert 0.2 < np.std(w1) < 0.6  # Rough check

    def test_serialization_roundtrip(self):
        """Genome should survive JSON serialization."""
        original = Genome.random([15, 16, 16, 4])

        data = original.to_dict()
        restored = Genome.from_dict(data)

        np.testing.assert_array_almost_equal(original.weights, restored.weights)
        assert original.layer_sizes == restored.layer_sizes

    def test_copy_independence(self):
        """Copied genome should be independent of original."""
        original = Genome.random([15, 16, 16, 4])
        copy = original.copy()

        # Modify copy
        copy.weights[0] = 999

        # Original should be unchanged
        assert original.weights[0] != 999

    def test_to_mlp_conversion(self):
        """Genome should convert to MLP with correct weights."""
        genome = Genome.random([15, 16, 16, 4])
        mlp = genome.to_mlp()

        # MLP weights should match genome
        np.testing.assert_array_almost_equal(mlp.get_weights(), genome.weights)

    def test_empty_genome(self):
        """Genome with None weights should have length 0."""
        genome = Genome(weights=None, layer_sizes=[15, 16, 16, 4])
        assert len(genome) == 0

    def test_from_dict_with_none_weights(self):
        """from_dict should handle None weights."""
        data = {'weights': None, 'layer_sizes': [15, 16, 4]}
        genome = Genome.from_dict(data)

        assert genome.weights is None
        assert genome.layer_sizes == [15, 16, 4]


class TestGenomeMLP_Integration:
    """Integration tests between Genome and MLP."""

    def test_genome_mlp_produces_same_output(self):
        """Genome converted to MLP should produce same outputs."""
        rng = np.random.RandomState(42)
        genome = Genome.random([15, 16, 16, 4], rng)

        mlp1 = genome.to_mlp()
        mlp2 = genome.to_mlp()

        x = np.random.randn(15)
        output1 = mlp1.forward(x)
        output2 = mlp2.forward(x)

        np.testing.assert_array_equal(output1, output2)

    def test_multiple_genomes_different_outputs(self):
        """Different genomes should produce different outputs."""
        genome1 = Genome.random([15, 16, 16, 4], np.random.RandomState(1))
        genome2 = Genome.random([15, 16, 16, 4], np.random.RandomState(2))

        mlp1 = genome1.to_mlp()
        mlp2 = genome2.to_mlp()

        x = np.random.randn(15)
        output1 = mlp1.forward(x)
        output2 = mlp2.forward(x)

        # Should be different (extremely unlikely to be equal)
        assert not np.allclose(output1, output2)
