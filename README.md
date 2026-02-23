# Personalized Study Schedule Optimization using MDP

A Markov Decision Process (MDP) system that computes the optimal 7-day study schedule for a student preparing for exams in Math, Science, and English. Solved from scratch using Policy Iteration in pure Python.

## Problem

A student has **7 days** before an exam covering three subjects. Each day they must choose one action:

| Action | Effect |
|--------|--------|
| **Study Math** | Attempt to increase math knowledge |
| **Study Science** | Attempt to increase science knowledge |
| **Study English** | Attempt to increase English knowledge |
| **Rest** | Recover energy (slight knowledge decay risk) |

Learning is **stochastic** — success depends on current energy level and existing knowledge. Studying drains energy, and studying while exhausted causes burnout with high penalties and risk of forgetting.

The MDP finds the **optimal policy**: the best action for every possible combination of knowledge levels, energy, and days remaining.

## MDP Formulation

**States** — `s = (k_math, k_science, k_english, energy, days_remaining)`

- Knowledge per subject: 0 (None), 1 (Basic), 2 (Good), 3 (Excellent)
- Energy: 0 (Exhausted), 1 (Normal), 2 (Energized)
- Days remaining: 0 (exam day, terminal) to 7
- Total: 4³ × 3 × 8 = **1,536 states**

**Transitions** — Probabilistic, depending on energy and current knowledge:

- Learning probability: `f(energy) × (1 - 0.2 × k)` where f = {0.05, 0.45, 0.75}
- Energy drops with probability 0.60 after studying
- Unstudied subjects forget with probability 0.05 (0.10 during rest)
- Rest recovers energy with probability 0.80

**Rewards:**

- Study (with energy): −0.5 per step
- Study (exhausted/burnout): −2.0 per step
- Rest: −0.1 per step
- Terminal (exam day): score based on total knowledge, balance bonus, and imbalance penalty

**Discount factor:** γ = 0.95

## Project Structure

```
study_schedule_mdp/
├── study_schedule_mdp.py   # Core MDP solver (pure Python, no dependencies)
├── visualize.py            # PNG figure generation (requires numpy + matplotlib)
├── visualize_html.py       # HTML/SVG report generation (no dependencies)
├── requirements.txt        # Python dependencies
├── output/
│   └── mdp_results.json    # Solver output (generated)
└── figures/                # Visualizations (generated)
    ├── slide1_mdp_formulation.png
    ├── slide2_results.png
    ├── policy_heatmap.png
    ├── policy_heatmap_unbalanced.png
    ├── convergence.png
    ├── policy_comparison.png
    ├── value_surface.png
    ├── sample_trajectory.png
    ├── slide1_formulation.html
    ├── slide2_results.html
    └── full_report.html
```

## Prerequisites

- Python 3.7 or higher

For PNG visualizations only:

```bash
pip install -r requirements.txt
```

The core MDP solver and HTML visualizations require **no external dependencies**.

## Usage

### Step 1: Run the MDP Solver

```bash
python study_schedule_mdp.py
```

This will:

1. Build the full state space (1,536 states)
2. Construct the stochastic transition model
3. Solve for the optimal policy using **Policy Iteration**
4. Validate against **Value Iteration**
5. Run **1,000 Monte Carlo simulations** across 6 starting scenarios
6. Compare 5 different policies (Optimal, Weakest-First, Round-Robin, Always-Math, Random)
7. Print results to the console and save to `output/mdp_results.json`

Expected runtime: a few seconds.

### Step 2: Generate Visualizations

**Option A — PNG figures** (requires numpy + matplotlib):

```bash
python visualize.py
```

Produces 8 publication-ready figures in `figures/`.

**Option B — HTML reports** (no dependencies):

```bash
python visualize_html.py
```

Produces 3 HTML files in `figures/`. Open in any web browser:

- `slide1_formulation.html` — MDP formulation overview
- `slide2_results.html` — Experimental results
- `full_report.html` — Complete report with all charts and analysis

### Execution Order

The visualization scripts depend on `output/mdp_results.json`, so always run the solver first:

```
study_schedule_mdp.py  →  visualize.py  and/or  visualize_html.py
```

## Output Explanation

### Console Output

The solver prints 8 sections:

1. **State space** — total and terminal state counts
2. **Transition model** — build time and probability verification
3. **Policy Iteration** — convergence progress (iterations, policy changes per step)
4. **Value Iteration** — validation showing policy agreement percentage and max value difference
5. **Sample optimal actions** — what the policy recommends for specific states
6. **Scenario experiments** — mean reward and final knowledge across 6 starting conditions
7. **Policy comparison** — how the optimal policy outperforms baselines
8. **Sample trajectory** — a day-by-day optimal study schedule

### Generated Figures

| Figure | Description |
|--------|-------------|
| `policy_heatmap.png` | Optimal action for each (energy, day) at balanced knowledge levels |
| `policy_heatmap_unbalanced.png` | How the policy adapts when one subject is weak |
| `convergence.png` | Policy iteration convergence (changes per iteration, evaluation sweeps) |
| `policy_comparison.png` | Bar chart comparing 5 strategies by reward and final knowledge |
| `value_surface.png` | State value as a function of days remaining |
| `sample_trajectory.png` | Day-by-day knowledge, energy, and action timeline |
| `slide1_mdp_formulation.png` | Presentation slide summarizing the MDP formulation |
| `slide2_results.png` | Presentation slide with composite experimental results |

## Interpreting the Results

### Policy Heatmaps

Each cell shows the optimal action (Study Math / Science / English / Rest) for a given energy level and number of days remaining. Key patterns:

- **Exhausted → Rest**: the policy always rests when energy is depleted
- **Early days → diverse study**: with many days left, the policy spreads study across subjects
- **Late days → targeted study**: with few days left, it focuses on the weakest subject

### Policy Comparison

The optimal policy (from Policy Iteration) consistently outperforms heuristic baselines:

- **Weakest-First**: good but doesn't manage energy optimally
- **Round-Robin**: wastes time on strong subjects
- **Always-Math**: neglects two subjects entirely
- **Random**: worst performance

### Scenarios

The solver tests 6 starting conditions to show how the policy adapts:

- Beginner with full vs. low energy
- Students weak in one specific subject
- Advanced students
- Unbalanced knowledge profiles

## Customization

Key parameters in `study_schedule_mdp.py` that can be adjusted:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `K_LEVELS` | 4 | Knowledge levels per subject (0 to 3) |
| `E_LEVELS` | 3 | Energy levels (0 to 2) |
| `TOTAL_DAYS` | 7 | Study days before exam |
| `GAMMA` | 0.95 | Discount factor |
| `ENERGY_LEARNING_FACTOR` | [0.05, 0.45, 0.75] | Learning probability by energy level |
| `ENERGY_DROP_PROB` | 0.60 | Probability energy decreases after studying |
| `ENERGY_RECOVERY_PROB` | 0.80 | Probability energy increases after resting |
| `FORGETTING_PROB_STUDY` | 0.05 | Forgetting probability for unstudied subjects |
| `FORGETTING_PROB_REST` | 0.10 | Forgetting probability during rest |

Increasing `K_LEVELS`, `E_LEVELS`, or `TOTAL_DAYS` will expand the state space and increase computation time.
