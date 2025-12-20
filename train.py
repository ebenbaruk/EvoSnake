#!/usr/bin/env python3
"""
EvoSnake Training Script

Train Snake agents using genetic algorithms with neural network controllers.

Usage:
    python train.py --config configs/baseline.yaml
    python train.py --config configs/baseline.yaml --seed 123
    python train.py --config configs/baseline.yaml --output experiments/my_run
"""

import argparse
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from ga.trainer import GATrainer
from viz.plotting import plot_fitness_curve, plot_food_curve


def main():
    parser = argparse.ArgumentParser(
        description="Train EvoSnake agents using genetic algorithms",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python train.py --config configs/baseline.yaml
    python train.py --config configs/baseline.yaml --seed 123
    python train.py --config configs/baseline.yaml --output experiments/custom_run
        """
    )
    parser.add_argument(
        "--config", "-c",
        required=True,
        help="Path to configuration YAML file"
    )
    parser.add_argument(
        "--seed", "-s",
        type=int,
        help="Override random seed from config"
    )
    parser.add_argument(
        "--output", "-o",
        help="Override output directory from config"
    )
    parser.add_argument(
        "--generations", "-g",
        type=int,
        help="Override number of generations"
    )
    parser.add_argument(
        "--population", "-p",
        type=int,
        help="Override population size"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output"
    )

    args = parser.parse_args()

    # Load configuration
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Apply CLI overrides
    if args.seed is not None:
        config['experiment']['seed'] = args.seed
    if args.output is not None:
        config['experiment']['output_dir'] = args.output
    if args.generations is not None:
        config['ga']['generations'] = args.generations
    if args.population is not None:
        config['ga']['population_size'] = args.population

    # Setup output directory
    output_dir = Path(config['experiment']['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config used
    with open(output_dir / 'config.yaml', 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

    # Create trainer and run
    trainer = GATrainer(config)

    if args.quiet:
        results = trainer.train()
    else:
        results = trainer.train()

    # Generate plots
    try:
        metrics_path = output_dir / 'metrics.csv'
        if metrics_path.exists():
            plot_fitness_curve(str(metrics_path), str(output_dir / 'plots/fitness.png'))
            plot_food_curve(str(metrics_path), str(output_dir / 'plots/food.png'))
            print(f"\nPlots saved to {output_dir / 'plots'}")
    except Exception as e:
        print(f"\nWarning: Could not generate plots: {e}")

    print(f"\nResults saved to: {output_dir}")
    print(f"Best genome: {output_dir / 'checkpoints/best.json'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
