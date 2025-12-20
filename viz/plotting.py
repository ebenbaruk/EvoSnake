"""Plotting utilities for training metrics visualization."""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend


def plot_fitness_curve(metrics_path: str, output_path: str = None) -> None:
    """Plot best and average fitness over generations.

    Args:
        metrics_path: Path to metrics.csv file
        output_path: Path to save plot (if None, displays interactively)
    """
    df = pd.read_csv(metrics_path)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(df['generation'], df['best_fitness'], label='Best Fitness', linewidth=2)
    ax.plot(df['generation'], df['avg_fitness'], label='Avg Fitness', linewidth=2, alpha=0.7)

    # Fill between for standard deviation
    if 'std_fitness' in df.columns:
        ax.fill_between(
            df['generation'],
            df['avg_fitness'] - df['std_fitness'],
            df['avg_fitness'] + df['std_fitness'],
            alpha=0.2,
            label='Std Dev'
        )

    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel('Fitness', fontsize=12)
    ax.set_title('Training Progress: Fitness Over Generations', fontsize=14)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_food_curve(metrics_path: str, output_path: str = None) -> None:
    """Plot best and average food collected over generations.

    Args:
        metrics_path: Path to metrics.csv file
        output_path: Path to save plot (if None, displays interactively)
    """
    df = pd.read_csv(metrics_path)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(df['generation'], df['best_food'], label='Best Food', linewidth=2, color='green')
    ax.plot(df['generation'], df['avg_food'], label='Avg Food', linewidth=2, alpha=0.7, color='lightgreen')

    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel('Food Collected', fontsize=12)
    ax.set_title('Training Progress: Food Collected Over Generations', fontsize=14)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_diversity(metrics_path: str, output_path: str = None) -> None:
    """Plot population diversity over generations.

    Args:
        metrics_path: Path to metrics.csv file
        output_path: Path to save plot (if None, displays interactively)
    """
    df = pd.read_csv(metrics_path)

    if 'diversity' not in df.columns:
        print("Warning: No diversity data in metrics file")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(df['generation'], df['diversity'], linewidth=2, color='purple')

    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel('Diversity (Avg Pairwise Distance)', fontsize=12)
    ax.set_title('Population Diversity Over Generations', fontsize=14)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150)
        plt.close()
    else:
        plt.show()


def create_summary_dashboard(experiment_dir: str, output_path: str = None) -> None:
    """Create multi-panel summary figure.

    Args:
        experiment_dir: Path to experiment output directory
        output_path: Path to save plot (if None, uses experiment_dir/plots/summary.png)
    """
    from pathlib import Path
    exp_path = Path(experiment_dir)
    metrics_path = exp_path / 'metrics.csv'

    if not metrics_path.exists():
        print(f"Error: metrics.csv not found in {experiment_dir}")
        return

    df = pd.read_csv(metrics_path)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Fitness
    ax1 = axes[0, 0]
    ax1.plot(df['generation'], df['best_fitness'], label='Best', linewidth=2)
    ax1.plot(df['generation'], df['avg_fitness'], label='Avg', linewidth=2, alpha=0.7)
    ax1.set_xlabel('Generation')
    ax1.set_ylabel('Fitness')
    ax1.set_title('Fitness Progress')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Food
    ax2 = axes[0, 1]
    ax2.plot(df['generation'], df['best_food'], label='Best', linewidth=2, color='green')
    ax2.plot(df['generation'], df['avg_food'], label='Avg', linewidth=2, alpha=0.7, color='lightgreen')
    ax2.set_xlabel('Generation')
    ax2.set_ylabel('Food Collected')
    ax2.set_title('Food Collection Progress')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Steps survived
    ax3 = axes[1, 0]
    ax3.plot(df['generation'], df['best_steps'], label='Best', linewidth=2, color='orange')
    ax3.plot(df['generation'], df['avg_steps'], label='Avg', linewidth=2, alpha=0.7, color='wheat')
    ax3.set_xlabel('Generation')
    ax3.set_ylabel('Steps Survived')
    ax3.set_title('Survival Progress')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Plot 4: Diversity
    ax4 = axes[1, 1]
    if 'diversity' in df.columns:
        ax4.plot(df['generation'], df['diversity'], linewidth=2, color='purple')
        ax4.set_ylabel('Diversity')
        ax4.set_title('Population Diversity')
    else:
        ax4.text(0.5, 0.5, 'No diversity data', ha='center', va='center', transform=ax4.transAxes)
    ax4.set_xlabel('Generation')
    ax4.grid(True, alpha=0.3)

    plt.suptitle('EvoSnake Training Summary', fontsize=16, fontweight='bold')
    plt.tight_layout()

    if output_path is None:
        output_path = exp_path / 'plots' / 'summary.png'

    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Summary dashboard saved to: {output_path}")
