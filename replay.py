#!/usr/bin/env python3
"""
EvoSnake Replay Script

Replay trained Snake agents from saved genomes.

Usage:
    python replay.py --genome experiments/baseline/checkpoints/best.json
    python replay.py --genome experiments/baseline/checkpoints/best.json --seed 42
    python replay.py --genome experiments/baseline/checkpoints/best.json --export replay.gif
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from agent.genome import Genome
from ga.population import evaluate_genome


def main():
    parser = argparse.ArgumentParser(
        description="Replay EvoSnake trained genomes",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python replay.py --genome experiments/baseline/checkpoints/best.json
    python replay.py --genome experiments/baseline/checkpoints/best.json --seed 42
    python replay.py --genome experiments/baseline/checkpoints/best.json --export replay.gif
    python replay.py --genome experiments/baseline/checkpoints/best.json --headless
        """
    )
    parser.add_argument(
        "--genome", "-g",
        required=True,
        help="Path to genome JSON file"
    )
    parser.add_argument(
        "--seed", "-s",
        type=int,
        default=42,
        help="Random seed for environment (default: 42)"
    )
    parser.add_argument(
        "--export", "-e",
        help="Export replay to GIF file"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without display (print results only)"
    )
    parser.add_argument(
        "--episodes", "-n",
        type=int,
        default=1,
        help="Number of episodes to run in headless mode (default: 1)"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="Frames per second for replay (default: 10)"
    )

    args = parser.parse_args()

    # Load genome
    genome_path = Path(args.genome)
    if not genome_path.exists():
        print(f"Error: Genome file not found: {genome_path}")
        sys.exit(1)

    with open(genome_path) as f:
        data = json.load(f)

    genome = Genome.from_dict(data['genome'])
    env_config = data.get('env_config', {'grid_size': 20})
    fitness_config = data.get('config', {}).get('fitness', {
        'food_weight': 100,
        'survival_weight': 0.1,
        'efficiency_weight': 0.05
    })

    print(f"Loaded genome from: {genome_path}")
    print(f"Grid size: {env_config.get('grid_size', 20)}")
    print(f"Genome weights: {len(genome)}")

    if args.headless:
        # Run evaluation and print results
        print(f"\nRunning {args.episodes} episode(s) in headless mode...")
        print("-" * 40)

        total_food = 0
        total_steps = 0
        results = []

        for ep in range(args.episodes):
            seed = args.seed + ep
            result = evaluate_genome(genome, env_config, seed, fitness_config)
            results.append(result)
            total_food += result['food_eaten']
            total_steps += result['steps_survived']

            print(f"Episode {ep + 1}: "
                  f"Food={result['food_eaten']:3d}, "
                  f"Steps={result['steps_survived']:4d}, "
                  f"Death={result['cause_of_death']}")

        print("-" * 40)
        print(f"Average food:  {total_food / args.episodes:.1f}")
        print(f"Average steps: {total_steps / args.episodes:.1f}")

    elif args.export:
        # Export to GIF
        try:
            from viz.renderer import SnakeRenderer
            renderer = SnakeRenderer(
                grid_size=env_config.get('grid_size', 20),
                cell_size=20,
                fps=args.fps
            )
            renderer.export_gif(genome, env_config, args.export, seed=args.seed)
            print(f"\nExported replay to: {args.export}")
            renderer.close()
        except ImportError as e:
            print(f"Error: Could not import renderer. Make sure pygame is installed.")
            print(f"Details: {e}")
            sys.exit(1)

    else:
        # Interactive replay
        try:
            from viz.renderer import SnakeRenderer
            renderer = SnakeRenderer(
                grid_size=env_config.get('grid_size', 20),
                cell_size=20,
                fps=args.fps
            )
            print("\nStarting interactive replay...")
            print("Controls: SPACE=pause, UP/DOWN=speed, R=restart, Q=quit")
            renderer.replay_with_controls(genome, env_config, seed=args.seed)
            renderer.close()
        except ImportError as e:
            print(f"Error: Could not import renderer. Make sure pygame is installed.")
            print(f"Details: {e}")
            print("\nTry running with --headless flag instead.")
            sys.exit(1)

    return 0


if __name__ == "__main__":
    sys.exit(main())
