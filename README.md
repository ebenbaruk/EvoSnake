<p align="center">
  <img src="https://img.shields.io/badge/python-3.8+-blue.svg" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT">
  <img src="https://img.shields.io/badge/PRs-welcome-brightgreen.svg" alt="PRs Welcome">
  <img src="https://img.shields.io/badge/tests-73%20passed-success.svg" alt="Tests: 73 passed">
</p>

<h1 align="center">EvoSnake</h1>

<p align="center">
  <strong>Train AI agents to master Snake using neuroevolution</strong>
</p>

<p align="center">
  Watch neural networks evolve from random behavior to expert gameplay through genetic algorithms.
  <br />
  No datasets. No labels. Just evolution.
</p>

<p align="center">
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-features">Features</a> •
  <a href="#-how-it-works">How It Works</a> •
  <a href="#-results">Results</a> •
  <a href="#-configuration">Configuration</a>
</p>

<p align="center">
  <img src="assets/demo.gif" alt="EvoSnake Demo" width="420">
</p>

<p align="center">
  <em>A neural network evolved through 130 generations, collecting 46+ food on average</em>
</p>

---

## Why EvoSnake?

Traditional machine learning requires massive datasets and careful labeling. **EvoSnake takes a different approach**: it evolves neural networks through natural selection, letting agents discover winning strategies on their own.

```
Generation 0:   Snake wanders aimlessly, hits walls         → 0.03 food avg
Generation 50:  Snake learns to seek food, avoid walls     → 5 food avg
Generation 100: Snake efficiently hunts, survives longer   → 46 food avg
```

**No training data. No reward engineering. Pure evolution.**

---

## Quick Start

### Installation

```bash
git clone https://github.com/yourusername/EvoSnake.git
cd EvoSnake
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Train Your First Agent

```bash
python train.py --config configs/baseline.yaml
```

Training takes ~10-15 minutes. Watch as fitness climbs from ~70 to ~5,000+.

### Watch It Play

```bash
# Interactive replay with Pygame (pre-trained model included)
python replay.py --genome models/pretrained/best.json

# Or evaluate in headless mode
python replay.py --genome models/pretrained/best.json --headless --episodes 10
```

### Controls (Interactive Mode)

| Key | Action |
|-----|--------|
| `SPACE` | Pause/Resume |
| `↑` / `↓` | Speed up/down |
| `R` | Restart episode |
| `N` | New random seed |
| `Q` | Quit |

---

## Features

### Core

- **Genetic Algorithm Engine** — Tournament selection, uniform crossover, Gaussian mutation, elitism
- **Neural Network Controller** — Lightweight MLP (596 parameters) using pure NumPy
- **Fast Simulation** — Headless mode evaluates 10,000+ episodes/minute
- **Deterministic** — Full reproducibility with seed control

### Visualization

- **Real-time Replay** — Watch your trained agents with Pygame
- **Training Curves** — Auto-generated fitness and food collection plots
- **GIF Export** — Share your best runs: `--export snake.gif`

### Engineering

- **YAML Configuration** — Tune every hyperparameter without touching code
- **Checkpointing** — Resume training, save best genomes
- **Comprehensive Tests** — 73 tests covering environment, GA, and integration
- **Modular Design** — Clean separation: environment, agent, GA, visualization

---

## How It Works

### Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        GENETIC ALGORITHM                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   Population (100 genomes)                                      │
│        │                                                        │
│        ▼                                                        │
│   ┌─────────┐    ┌─────────────┐    ┌──────────────┐           │
│   │ Evaluate │───▶│   Select    │───▶│   Crossover  │           │
│   │ Fitness  │    │  (Tournament)│    │   (Uniform)  │           │
│   └─────────┘    └─────────────┘    └──────────────┘           │
│        ▲                                    │                   │
│        │              ┌──────────┐          │                   │
│        └──────────────│  Mutate  │◀─────────┘                   │
│                       │(Gaussian)│                              │
│                       └──────────┘                              │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Neural Network

Each snake is controlled by a small neural network:

```
Input (15 features)          Hidden Layer 1       Hidden Layer 2       Output (4 actions)
                                  (16)                 (16)
┌─────────────────┐
│ Danger (3)      │──┐
│ • straight      │  │        ┌────────┐         ┌────────┐         ┌─────────────┐
│ • left          │  ├───────▶│  ReLU  │────────▶│  ReLU  │────────▶│ UP/DOWN/    │
│ • right         │  │        │   16   │         │   16   │         │ LEFT/RIGHT  │
├─────────────────┤  │        └────────┘         └────────┘         └─────────────┘
│ Food Dir (4)    │──┤
│ • up/down/l/r   │  │
├─────────────────┤  │        Total: 596 learnable parameters
│ Direction (4)   │──┤        (15×16 + 16) + (16×16 + 16) + (16×4 + 4)
│ • one-hot       │  │
├─────────────────┤  │
│ Wall Dist (4)   │──┘
│ • normalized    │
└─────────────────┘
```

### Fitness Function

```python
fitness = (food_eaten × 100) + (steps_survived × 0.1) − (steps_to_food × 0.05)
```

- **Food**: Primary objective (+100 per food)
- **Survival**: Secondary signal (encourages staying alive)
- **Efficiency**: Penalty for wandering (encourages direct paths)

---

## Results

### Training Progress

After 130 generations of evolution:

| Metric | Generation 0 | Generation 130 | Improvement |
|--------|--------------|----------------|-------------|
| Best Fitness | 68 | 5,776 | **85×** |
| Avg Food | 0.03 | 13.8 | **460×** |
| Best Food | 0.7 | 56.7 | **81×** |

### Final Agent Performance

Evaluated on 20 episodes with different seeds:

| Metric | Value |
|--------|-------|
| **Average Food** | 46.2 |
| **Best Episode** | 67 food |
| **Average Survival** | 1,694 steps |

> **Target: 25 food** → **Achieved: 46.2 food** (184% of target)

### Learning Curves

<p align="center">
  <img src="assets/fitness_curve.png" alt="Fitness Curve" width="48%">
  <img src="assets/food_curve.png" alt="Food Curve" width="48%">
</p>

The fitness curve shows clear evolutionary progress:

1. **Exploration Phase** (Gen 0-20): Random mutations discover basic survival
2. **Rapid Learning** (Gen 20-80): Population converges on food-seeking behavior
3. **Refinement** (Gen 80+): Optimization of movement efficiency

---

## Configuration

All hyperparameters are controlled via YAML:

```yaml
# configs/baseline.yaml

experiment:
  name: "baseline"
  seed: 42                    # Reproducibility

environment:
  grid_size: 20               # 20×20 grid
  max_steps_base: 100         # Base step limit
  steps_per_food: 100         # Bonus steps per food

agent:
  layer_sizes: [15, 16, 16, 4]  # Network architecture

ga:
  population_size: 100        # Genomes per generation
  generations: 200            # Training length
  tournament_size: 5          # Selection pressure
  crossover_rate: 0.8         # Crossover probability
  mutation_rate: 0.1          # Mutation probability
  mutation_sigma: 0.3         # Mutation strength
  elitism_count: 2            # Preserved top genomes

fitness:
  food_weight: 100            # Reward per food
  survival_weight: 0.1        # Reward per step
  efficiency_weight: 0.05     # Penalty for slow food-finding
```

### CLI Options

```bash
# Override config values from command line
python train.py --config configs/baseline.yaml \
    --seed 123 \
    --generations 300 \
    --population 200 \
    --output experiments/my_run
```

---

## Project Structure

```
EvoSnake/
├── environment/
│   └── snake_env.py      # Game logic, feature extraction
├── agent/
│   ├── mlp.py            # Neural network (NumPy)
│   └── genome.py         # Weight encoding/serialization
├── ga/
│   ├── selection.py      # Tournament selection
│   ├── crossover.py      # Uniform crossover
│   ├── mutation.py       # Gaussian mutation
│   ├── population.py     # Population management
│   └── trainer.py        # Training loop orchestration
├── viz/
│   ├── renderer.py       # Pygame visualization
│   └── plotting.py       # Matplotlib training curves
├── models/
│   └── pretrained/       # Pre-trained checkpoints
│       └── best.json     # Ready-to-use trained agent
├── configs/
│   └── baseline.yaml     # Default configuration
├── tests/                # 73 comprehensive tests
├── train.py              # Training entry point
├── replay.py             # Replay entry point
└── requirements.txt
```

---

## Advanced Usage

### Export GIF

```bash
python replay.py --genome models/pretrained/best.json \
    --export replay.gif --fps 15
```

### Compare Configurations

```bash
# Train with different settings
python train.py --config configs/baseline.yaml --output exp/baseline
python train.py --config configs/large_pop.yaml --output exp/large_pop

# Compare results
python -c "import pandas as pd; \
    df1 = pd.read_csv('exp/baseline/metrics.csv'); \
    df2 = pd.read_csv('exp/large_pop/metrics.csv'); \
    print(f'Baseline best: {df1.best_fitness.max():.0f}'); \
    print(f'Large pop best: {df2.best_fitness.max():.0f}')"
```

### Run Tests

```bash
pytest tests/ -v              # All tests
pytest tests/ -v --cov=.      # With coverage
pytest tests/test_ga.py -v    # Specific module
```

---

## Extending EvoSnake

### Custom Fitness Function

Edit `ga/population.py`:

```python
def calculate_fitness(food_eaten, steps_survived, steps_to_food, config):
    # Your custom fitness logic here
    return food_eaten * 100 + some_bonus - some_penalty
```

### Different Network Architecture

Edit `configs/baseline.yaml`:

```yaml
agent:
  layer_sizes: [15, 32, 32, 4]  # Deeper network
```

### New Selection Strategy

Add to `ga/selection.py`:

```python
def roulette_select(population, fitnesses, rng):
    # Implement fitness-proportionate selection
    ...
```
---

## License

MIT License — feel free to use this for learning, research, or building something cool.

---

<p align="center">
  <strong>Built with NumPy, Pygame, and evolutionary pressure</strong>
  <br />
  <sub>No snakes were harmed in the making of this project</sub>
</p>
