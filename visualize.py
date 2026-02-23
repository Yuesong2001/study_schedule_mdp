"""
Generate presentation-ready figures for the Study Schedule MDP project.

Requires: pip install numpy matplotlib

Produces (in figures/ directory):
  slide1_mdp_formulation.png   — MDP formulation diagram (Slide 1)
  slide2_results.png           — Experimental results composite (Slide 2)
  policy_heatmap.png           — Optimal policy heatmaps (balanced states)
  policy_heatmap_unbalanced.png — Policy when one subject is weak
  convergence.png              — Policy iteration convergence
  policy_comparison.png        — Bar chart comparing 5 policies
  value_surface.png            — Value function vs days remaining
  sample_trajectory.png        — Sample study schedule over 7 days
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.gridspec import GridSpec

# ── Configuration ─────────────────────────────────────────────
SUBJECTS = ["Math", "Science", "English"]
ACTIONS = ["Study Math", "Study Science", "Study English", "Rest"]
K_LABELS = ["None", "Basic", "Good", "Excellent"]
E_LABELS = ["Exhausted", "Normal", "Energized"]
K_LEVELS = 4
E_LEVELS = 3
TOTAL_DAYS = 7
NUM_ACTIONS = 4

ACTION_COLORS = ["#2196F3", "#4CAF50", "#FF9800", "#9E9E9E"]
ACTION_SHORT = ["Math", "Sci", "Eng", "Rest"]

os.makedirs("figures", exist_ok=True)

# ── Load results ──────────────────────────────────────────────
with open("output/mdp_results.json", "r") as f:
    data = json.load(f)

history = data["pi_history"]
results = data["results"]
comparison = data["comparison"]
pi_time = data["pi_time"]
n_states = data["n_states"]
policy_map = data["policy_map"]


def get_action(km, ks, ke, e, d):
    key = f"{km},{ks},{ke},{e},{d}"
    if key in policy_map:
        return policy_map[key]["action"]
    return -1


def get_value(km, ks, ke, e, d):
    key = f"{km},{ks},{ke},{e},{d}"
    if key in policy_map:
        return policy_map[key]["value"]
    return 0.0


# ══════════════════════════════════════════════════════════════
#  SLIDE 1 — MDP Formulation
# ══════════════════════════════════════════════════════════════
def make_slide1():
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.suptitle("Personalized Study Schedule — MDP Formulation",
                 fontsize=22, fontweight="bold", y=0.97)

    gs = GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35,
                  left=0.06, right=0.94, top=0.90, bottom=0.05)

    # States
    ax = fig.add_subplot(gs[0, 0])
    ax.axis("off")
    ax.set_title("States  S", fontsize=15, fontweight="bold", loc="left", color="#1565C0")
    text = (
        r"$s = (k_{\mathrm{math}},\; k_{\mathrm{sci}},\; k_{\mathrm{eng}},\; e,\; d)$"
        "\n\n"
        r"$k_i \in \{0,1,2,3\}$  — knowledge (None → Excellent)"
        "\n"
        r"$e \in \{0,1,2\}$        — energy  (Exhausted → Energized)"
        "\n"
        r"$d \in \{0,1,...,7\}$    — days left  ($d\!=\!0$ terminal)"
        "\n\n"
        f"Total: $4^3 \\times 3 \\times 8 = {n_states}$ states"
    )
    ax.text(0.02, 0.95, text, transform=ax.transAxes, fontsize=11,
            va="top", ha="left", family="serif",
            bbox=dict(boxstyle="round,pad=0.4", fc="#E3F2FD", ec="#90CAF9"))

    # Actions
    ax = fig.add_subplot(gs[0, 1])
    ax.axis("off")
    ax.set_title("Actions  A", fontsize=15, fontweight="bold", loc="left", color="#2E7D32")
    action_text = (
        r"$a \in \{\mathrm{Study\ Math},\; \mathrm{Study\ Science},$"
        "\n"
        r"$\qquad\quad \mathrm{Study\ English},\; \mathrm{Rest}\}$"
        "\n\n"
        "• Study actions attempt to increase subject knowledge\n"
        "• Rest recovers energy but knowledge may decay slightly"
    )
    ax.text(0.02, 0.95, action_text, transform=ax.transAxes, fontsize=11,
            va="top", ha="left", family="serif",
            bbox=dict(boxstyle="round,pad=0.4", fc="#E8F5E9", ec="#A5D6A7"))

    # Transitions
    ax = fig.add_subplot(gs[1, 0])
    ax.axis("off")
    ax.set_title("Transitions  T(s'|s,a)", fontsize=15, fontweight="bold",
                 loc="left", color="#E65100")
    trans_text = (
        "Study subject $i$ with energy $e$, knowledge $k_i$:\n"
        r"  $P(k_i\!+\!1) = f(e) \cdot (1 - 0.2\,k_i)$"
        "\n"
        r"  $f(e)$: Exhausted=0.05, Normal=0.45, Energized=0.75"
        "\n"
        "  Energy drops with prob 0.60 after studying\n"
        "  Other subjects forget with prob 0.05\n\n"
        "Rest:  energy recovers (p=0.80), all forget (p=0.10)"
    )
    ax.text(0.02, 0.95, trans_text, transform=ax.transAxes, fontsize=10.5,
            va="top", ha="left", family="serif",
            bbox=dict(boxstyle="round,pad=0.4", fc="#FFF3E0", ec="#FFCC80"))

    # Rewards
    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    ax.set_title("Rewards  R(s,a)", fontsize=15, fontweight="bold",
                 loc="left", color="#AD1457")
    reward_text = (
        "Step rewards:\n"
        "  Study (energy >= 1):   -0.5   (effort cost)\n"
        "  Study (exhausted):      -2.0   (burnout penalty)\n"
        "  Rest:                          -0.1   (time cost)\n\n"
        "Terminal reward (exam day, $d$=0):\n"
        r"  $R = \frac{10 \sum k_i}{9}"
        r" + \frac{2 \min(k_i)}{3}"
        r" - 1.5\, \sigma(k)$"
    )
    ax.text(0.02, 0.95, reward_text, transform=ax.transAxes, fontsize=10.5,
            va="top", ha="left", family="serif",
            bbox=dict(boxstyle="round,pad=0.4", fc="#FCE4EC", ec="#F48FB1"))

    # Discount + Objective
    ax = fig.add_subplot(gs[2, :])
    ax.axis("off")
    n_iters = history["total_iterations"]
    obj_text = (
        r"Discount factor: $\gamma = 0.95$"
        "                    "
        r"Objective: $\pi^* = \arg\max_\pi \; \mathbb{E}\!\left["
        r"\sum_{t=0}^{T} \gamma^t R_t \;\middle|\; \pi \right]$"
        "                    "
        f"Solved via Policy Iteration  (converged in {n_iters} iterations, {pi_time:.1f}s)"
    )
    ax.text(0.5, 0.6, obj_text, transform=ax.transAxes, fontsize=13,
            va="center", ha="center", family="serif",
            bbox=dict(boxstyle="round,pad=0.5", fc="#F3E5F5", ec="#CE93D8"))

    fig.savefig("figures/slide1_mdp_formulation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("  -> figures/slide1_mdp_formulation.png")


# ══════════════════════════════════════════════════════════════
#  Policy Heatmap (balanced knowledge)
# ══════════════════════════════════════════════════════════════
def make_policy_heatmap():
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor="white")
    fig.suptitle("Optimal Policy Heatmap — Balanced Knowledge States (k,k,k)",
                 fontsize=17, fontweight="bold")

    for k_idx, ax in enumerate(axes.flat):
        grid = np.full((E_LEVELS, TOTAL_DAYS), -1, dtype=int)
        for e in range(E_LEVELS):
            for d in range(1, TOTAL_DAYS + 1):
                grid[e, d - 1] = get_action(k_idx, k_idx, k_idx, e, d)

        img = np.zeros((*grid.shape, 3))
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                c = matplotlib.colors.to_rgb(ACTION_COLORS[grid[i, j]])
                img[i, j] = c

        ax.imshow(img, aspect="auto", origin="lower")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, ACTION_SHORT[grid[i, j]],
                        ha="center", va="center", fontsize=9, fontweight="bold",
                        color="white",
                        path_effects=[pe.withStroke(linewidth=2, foreground="black")])

        ax.set_xticks(range(TOTAL_DAYS))
        ax.set_xticklabels(range(1, TOTAL_DAYS + 1))
        ax.set_yticks(range(E_LEVELS))
        ax.set_yticklabels(E_LABELS)
        ax.set_xlabel("Days Remaining")
        ax.set_ylabel("Energy Level")
        ax.set_title(f"Knowledge = ({k_idx},{k_idx},{k_idx})  [{K_LABELS[k_idx]}]",
                     fontsize=12)

    patches = [mpatches.Patch(color=ACTION_COLORS[i], label=ACTIONS[i]) for i in range(4)]
    fig.legend(handles=patches, loc="lower center", ncol=4, fontsize=11,
               frameon=True, fancybox=True)
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fig.savefig("figures/policy_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  -> figures/policy_heatmap.png")


# ══════════════════════════════════════════════════════════════
#  Policy Heatmap (unbalanced: one subject weak)
# ══════════════════════════════════════════════════════════════
def make_policy_heatmap_unbalanced():
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor="white")
    fig.suptitle("Optimal Policy — One Subject Weak (k=0), Others Good (k=2), Energy=Energized",
                 fontsize=14, fontweight="bold")

    configs = [
        ("Math Weak: (0,2,2)", lambda d: get_action(0, 2, 2, 2, d)),
        ("Science Weak: (2,0,2)", lambda d: get_action(2, 0, 2, 2, d)),
        ("English Weak: (2,2,0)", lambda d: get_action(2, 2, 0, 2, d)),
    ]

    for ax, (title, fn) in zip(axes, configs):
        actions_over_days = [fn(d) for d in range(1, TOTAL_DAYS + 1)]
        colors = [ACTION_COLORS[a] for a in actions_over_days]
        ax.bar(range(1, TOTAL_DAYS + 1), [1] * TOTAL_DAYS, color=colors, edgecolor="white",
               linewidth=1.5)
        for d, a in enumerate(actions_over_days):
            ax.text(d + 1, 0.5, ACTION_SHORT[a], ha="center", va="center",
                    fontsize=12, fontweight="bold", color="white",
                    path_effects=[pe.withStroke(linewidth=2, foreground="black")])
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_xlabel("Days Remaining", fontsize=11)
        ax.set_title(title, fontsize=12)

    patches = [mpatches.Patch(color=ACTION_COLORS[i], label=ACTIONS[i]) for i in range(4)]
    fig.legend(handles=patches, loc="lower center", ncol=4, fontsize=11)
    fig.tight_layout(rect=[0, 0.10, 1, 0.90])
    fig.savefig("figures/policy_heatmap_unbalanced.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  -> figures/policy_heatmap_unbalanced.png")


# ══════════════════════════════════════════════════════════════
#  Convergence Plot
# ══════════════════════════════════════════════════════════════
def make_convergence():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), facecolor="white")
    fig.suptitle("Policy Iteration Convergence", fontsize=16, fontweight="bold")

    iters = list(range(1, len(history["policy_changes"]) + 1))

    ax1.bar(iters, history["policy_changes"], color="#1976D2", edgecolor="white", linewidth=1.2)
    for i, v in enumerate(history["policy_changes"]):
        ax1.text(iters[i], v + max(history["policy_changes"]) * 0.02, str(v),
                 ha="center", fontsize=10, fontweight="bold")
    ax1.set_xlabel("PI Iteration", fontsize=12)
    ax1.set_ylabel("# Policy Changes (states)", fontsize=12)
    ax1.set_title("Policy Changes per Iteration", fontsize=13)
    ax1.set_xticks(iters)
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(iters, history["eval_iters"], color="#388E3C", edgecolor="white", linewidth=1.2)
    for i, v in enumerate(history["eval_iters"]):
        ax2.text(iters[i], v + max(history["eval_iters"]) * 0.02, str(v),
                 ha="center", fontsize=10, fontweight="bold")
    ax2.set_xlabel("PI Iteration", fontsize=12)
    ax2.set_ylabel("Evaluation Sweeps to Converge", fontsize=12)
    ax2.set_title("Policy Evaluation Sweeps per Iteration", fontsize=13)
    ax2.set_xticks(iters)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig("figures/convergence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  -> figures/convergence.png")


# ══════════════════════════════════════════════════════════════
#  Policy Comparison Bar Chart
# ══════════════════════════════════════════════════════════════
def make_comparison():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), facecolor="white")
    fig.suptitle("Policy Comparison — Starting from (0,0,0) E=Energized, 1000 Simulations",
                 fontsize=14, fontweight="bold")

    names = list(comparison.keys())
    means = [comparison[n]["mean"] for n in names]
    stds = [comparison[n]["std"] for n in names]
    total_k = [comparison[n]["mean_total_k"] for n in names]

    colors = ["#1976D2", "#43A047", "#FB8C00", "#8E24AA", "#E53935"]
    short = ["Optimal\n(PI)", "Weakest-\nFirst", "Round-\nRobin", "Always-\nMath", "Random"]

    bars1 = ax1.bar(short, means, yerr=stds, color=colors, edgecolor="white",
                    capsize=5, error_kw={"lw": 1.5})
    ax1.set_ylabel("Mean Total Reward", fontsize=12)
    ax1.set_title("Total Reward (higher = better)", fontsize=13)
    ax1.grid(axis="y", alpha=0.3)
    for i, v in enumerate(means):
        ax1.text(i, v + stds[i] + 0.15, f"{v:.2f}", ha="center", fontsize=10,
                 fontweight="bold")

    bars2 = ax2.bar(short, total_k, color=colors, edgecolor="white")
    ax2.set_ylabel("Mean Total Final Knowledge", fontsize=12)
    ax2.set_title("Final Knowledge (higher = better)", fontsize=13)
    ax2.grid(axis="y", alpha=0.3)
    for i, v in enumerate(total_k):
        ax2.text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig("figures/policy_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  -> figures/policy_comparison.png")


# ══════════════════════════════════════════════════════════════
#  Value Function Surface
# ══════════════════════════════════════════════════════════════
def make_value_surface():
    fig, ax = plt.subplots(figsize=(10, 6), facecolor="white")

    for k in range(K_LEVELS):
        vals = []
        days = list(range(1, TOTAL_DAYS + 1))
        for d in days:
            v = get_value(k, k, k, 2, d)
            vals.append(v)
        ax.plot(days, vals, "o-", label=f"K=({k},{k},{k}) {K_LABELS[k]}",
                linewidth=2.5, markersize=7)

    ax.set_xlabel("Days Remaining", fontsize=13)
    ax.set_ylabel("State Value  V(s)", fontsize=13)
    ax.set_title("Value Function — Balanced Knowledge, Energy=Energized",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(alpha=0.3)
    ax.set_xticks(range(1, TOTAL_DAYS + 1))
    fig.tight_layout()
    fig.savefig("figures/value_surface.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  -> figures/value_surface.png")


# ══════════════════════════════════════════════════════════════
#  Sample Trajectory Visualization
# ══════════════════════════════════════════════════════════════
def make_trajectory():
    traj = results["Beginner, Full Energy (0,0,0) E=2"]["trajectory"]

    days, km_l, ks_l, ke_l, energy_l, action_l = [], [], [], [], [], []
    for step in traj:
        s = step["state"]
        days.append(s[4])
        km_l.append(s[0])
        ks_l.append(s[1])
        ke_l.append(s[2])
        energy_l.append(s[3])
        action_l.append(step["action"])

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 9), facecolor="white",
                                         sharex=True)
    fig.suptitle("Sample Optimal Study Schedule — Beginner, Full Energy",
                 fontsize=15, fontweight="bold")

    x = list(range(len(days)))

    # Knowledge progression
    ax1.plot(x, km_l, "s-", color="#2196F3", label="Math", lw=2.5, ms=9)
    ax1.plot(x, ks_l, "^-", color="#4CAF50", label="Science", lw=2.5, ms=9)
    ax1.plot(x, ke_l, "D-", color="#FF9800", label="English", lw=2.5, ms=9)
    ax1.set_ylabel("Knowledge Level", fontsize=12)
    ax1.set_yticks(range(K_LEVELS))
    ax1.set_yticklabels(K_LABELS)
    ax1.legend(fontsize=10, loc="upper left")
    ax1.grid(alpha=0.3)
    ax1.set_title("Knowledge Progression", fontsize=13)

    # Energy
    ax2.plot(x, energy_l, "o-", color="#E91E63", lw=2.5, ms=9)
    ax2.fill_between(x, energy_l, alpha=0.15, color="#E91E63")
    ax2.set_ylabel("Energy Level", fontsize=12)
    ax2.set_yticks(range(E_LEVELS))
    ax2.set_yticklabels(E_LABELS)
    ax2.grid(alpha=0.3)
    ax2.set_title("Energy Over Time", fontsize=13)

    # Actions taken
    action_map = {"Study Math": 0, "Study Science": 1, "Study English": 2, "Rest": 3, "Exam": 4}
    a_colors_ext = ACTION_COLORS + ["#F44336"]
    a_labels_ext = ACTION_SHORT + ["Exam"]
    a_indices = [action_map.get(a, 4) for a in action_l]

    bar_colors = [a_colors_ext[ai] for ai in a_indices]
    ax3.bar(x, [1] * len(x), color=bar_colors, edgecolor="white", linewidth=1.5)
    for i, ai in enumerate(a_indices):
        ax3.text(i, 0.5, a_labels_ext[ai], ha="center", va="center",
                 fontsize=10, fontweight="bold", color="white",
                 path_effects=[pe.withStroke(linewidth=2, foreground="black")])
    ax3.set_yticks([])
    ax3.set_xlabel("Time Step", fontsize=12)
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"Day {d}" if d > 0 else "Exam" for d in days], rotation=45)
    ax3.set_title("Actions Taken", fontsize=13)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig("figures/sample_trajectory.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  -> figures/sample_trajectory.png")


# ══════════════════════════════════════════════════════════════
#  Scenario Results
# ══════════════════════════════════════════════════════════════
def make_scenario_results():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor="white")
    fig.suptitle("Experimental Results Across Starting Scenarios (1000 Simulations Each)",
                 fontsize=15, fontweight="bold")

    names = list(results.keys())
    short = [n.split("(")[0].strip() for n in names]
    means = [results[n]["mean_reward"] for n in names]
    stds = [results[n]["std_reward"] for n in names]
    mk = [results[n]["mean_knowledge"] for n in names]

    sc_colors = ["#1976D2", "#E53935", "#43A047", "#FB8C00", "#8E24AA", "#00897B"]

    ax1.barh(short, means, xerr=stds, color=sc_colors, edgecolor="white",
             capsize=4, height=0.6)
    ax1.set_xlabel("Mean Total Reward", fontsize=12)
    ax1.set_title("Total Reward by Scenario", fontsize=13)
    ax1.grid(axis="x", alpha=0.3)
    for i, v in enumerate(means):
        ax1.text(v + stds[i] + 0.1, i, f"{v:.2f}", va="center", fontsize=10, fontweight="bold")

    x_pos = np.arange(len(names))
    w = 0.25
    for j, subj in enumerate(SUBJECTS):
        vals = [mk[i][j] for i in range(len(names))]
        ax2.bar(x_pos + j * w, vals, w, label=subj,
                color=["#2196F3", "#4CAF50", "#FF9800"][j], edgecolor="white")
    ax2.set_xticks(x_pos + w)
    ax2.set_xticklabels(short, rotation=30, ha="right", fontsize=9)
    ax2.set_ylabel("Mean Final Knowledge Level", fontsize=12)
    ax2.set_title("Final Knowledge by Subject & Scenario", fontsize=13)
    ax2.legend(fontsize=10)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig("figures/scenario_results.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  -> figures/scenario_results.png")


# ══════════════════════════════════════════════════════════════
#  SLIDE 2 — Composite Results Figure
# ══════════════════════════════════════════════════════════════
def make_slide2():
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.suptitle("Experimental Results — Policy Iteration Performance",
                 fontsize=20, fontweight="bold", y=0.98)

    gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35,
                  left=0.06, right=0.96, top=0.91, bottom=0.08)

    # (a) Convergence
    ax = fig.add_subplot(gs[0, 0])
    iters = list(range(1, len(history["policy_changes"]) + 1))
    ax.bar(iters, history["policy_changes"], color="#1976D2", edgecolor="white")
    for i, v in enumerate(history["policy_changes"]):
        ax.text(iters[i], v + max(history["policy_changes"]) * 0.03, str(v),
                ha="center", fontsize=9, fontweight="bold")
    ax.set_xlabel("PI Iteration")
    ax.set_ylabel("Policy Changes")
    ax.set_title("(a) Convergence", fontsize=12, fontweight="bold")
    ax.set_xticks(iters)
    ax.grid(axis="y", alpha=0.3)

    # (b) Policy comparison
    ax = fig.add_subplot(gs[0, 1])
    names_c = list(comparison.keys())
    means_c = [comparison[n]["mean"] for n in names_c]
    colors_c = ["#1976D2", "#43A047", "#FB8C00", "#8E24AA", "#E53935"]
    short_c = ["Optimal", "Weak-1st", "RR", "Math-only", "Random"]
    ax.bar(short_c, means_c, color=colors_c, edgecolor="white")
    ax.set_ylabel("Mean Reward")
    ax.set_title("(b) Policy Comparison", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(means_c):
        ax.text(i, v + 0.12, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold")

    # (c) Policy heatmap (k=0,0,0)
    ax = fig.add_subplot(gs[0, 2])
    grid = np.full((E_LEVELS, TOTAL_DAYS), -1, dtype=int)
    for e in range(E_LEVELS):
        for d in range(1, TOTAL_DAYS + 1):
            grid[e, d - 1] = get_action(0, 0, 0, e, d)
    img = np.zeros((*grid.shape, 3))
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            img[i, j] = matplotlib.colors.to_rgb(ACTION_COLORS[grid[i, j]])
    ax.imshow(img, aspect="auto", origin="lower")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, ACTION_SHORT[grid[i, j]], ha="center", va="center",
                    fontsize=8, fontweight="bold", color="white",
                    path_effects=[pe.withStroke(linewidth=2, foreground="black")])
    ax.set_xticks(range(TOTAL_DAYS))
    ax.set_xticklabels(range(1, TOTAL_DAYS + 1))
    ax.set_yticks(range(E_LEVELS))
    ax.set_yticklabels(E_LABELS, fontsize=8)
    ax.set_xlabel("Days Left")
    ax.set_title("(c) Policy K=(0,0,0)", fontsize=12, fontweight="bold")

    # (d) Scenario rewards
    ax = fig.add_subplot(gs[1, 0])
    sc_names = list(results.keys())
    sc_short = [n.split("(")[0].strip() for n in sc_names]
    sc_means = [results[n]["mean_reward"] for n in sc_names]
    sc_stds = [results[n]["std_reward"] for n in sc_names]
    sc_colors = ["#1976D2", "#E53935", "#43A047", "#FB8C00", "#8E24AA", "#00897B"]
    ax.barh(sc_short, sc_means, xerr=sc_stds, color=sc_colors, height=0.55,
            capsize=3, edgecolor="white")
    ax.set_xlabel("Mean Reward")
    ax.set_title("(d) Reward by Scenario", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    # (e) Sample trajectory
    ax = fig.add_subplot(gs[1, 1])
    traj = results["Beginner, Full Energy (0,0,0) E=2"]["trajectory"]
    steps = list(range(len(traj)))
    km_l = [t["state"][0] for t in traj]
    ks_l = [t["state"][1] for t in traj]
    ke_l = [t["state"][2] for t in traj]
    ax.plot(steps, km_l, "s-", color="#2196F3", label="Math", lw=2, ms=6)
    ax.plot(steps, ks_l, "^-", color="#4CAF50", label="Science", lw=2, ms=6)
    ax.plot(steps, ke_l, "D-", color="#FF9800", label="English", lw=2, ms=6)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Knowledge")
    ax.set_yticks(range(K_LEVELS))
    ax.set_yticklabels(K_LABELS, fontsize=8)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("(e) Knowledge Progression", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)

    # (f) Final knowledge by scenario
    ax = fig.add_subplot(gs[1, 2])
    x_pos = np.arange(len(sc_names))
    mk = [results[n]["mean_knowledge"] for n in sc_names]
    w = 0.25
    for j, subj in enumerate(SUBJECTS):
        vals = [mk[i][j] for i in range(len(sc_names))]
        ax.bar(x_pos + j * w, vals, w, label=subj,
               color=["#2196F3", "#4CAF50", "#FF9800"][j], edgecolor="white")
    ax.set_xticks(x_pos + w)
    ax.set_xticklabels(sc_short, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("Mean Knowledge")
    ax.legend(fontsize=8)
    ax.set_title("(f) Final Knowledge", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    fig.savefig("figures/slide2_results.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("  -> figures/slide2_results.png")


# ══════════════════════════════════════════════════════════════
#  Run All
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating presentation figures ...\n")
    make_slide1()
    make_policy_heatmap()
    make_policy_heatmap_unbalanced()
    make_convergence()
    make_comparison()
    make_value_surface()
    make_trajectory()
    make_scenario_results()
    make_slide2()
    print("\nAll figures saved to  figures/  directory.")
    print("Key slides:")
    print("  Slide 1: figures/slide1_mdp_formulation.png")
    print("  Slide 2: figures/slide2_results.png")
