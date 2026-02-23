"""
Personalized Study Schedule Optimization using Markov Decision Process
with Policy Iteration — Built from Scratch (Pure Python, No External Dependencies)

MDP Formulation:
  States:  s = (k_math, k_science, k_english, energy, days_remaining)
           k_i ∈ {0,1,2,3}  — knowledge level (None/Basic/Good/Excellent)
           energy ∈ {0,1,2}  — Exhausted/Normal/Energized
           day ∈ {0,1,...,7}  — days left (0 = exam, terminal)

  Actions: a ∈ {Study Math, Study Science, Study English, Rest}

  Transitions: Stochastic; depend on energy level and current knowledge
  Rewards:  Terminal exam score + step costs for effort / burnout
  Discount: γ = 0.95
"""

import math
import random
import time
import json
import os

# ================================================================
#  Constants
# ================================================================
K_LEVELS = 4        # Knowledge: 0 (None) -> 3 (Excellent)
E_LEVELS = 3        # Energy:    0 (Exhausted) -> 2 (Energized)
TOTAL_DAYS = 7      # 7 study days before exam (day 0 = exam)
NUM_SUBJECTS = 3
NUM_ACTIONS = 4
GAMMA = 0.95

SUBJECTS = ["Math", "Science", "English"]
ACTIONS = ["Study Math", "Study Science", "Study English", "Rest"]
K_LABELS = ["None", "Basic", "Good", "Excellent"]
E_LABELS = ["Exhausted", "Normal", "Energized"]

# ================================================================
#  Realistic transition parameters (calibrated to student behavior)
# ================================================================
ENERGY_LEARNING_FACTOR = [0.05, 0.45, 0.75]
FORGETTING_PROB_STUDY = 0.05
FORGETTING_PROB_REST = 0.10
ENERGY_DROP_PROB = 0.60
ENERGY_RECOVERY_PROB = 0.80
BURNOUT_FORGET_PROB = 0.20
BURNOUT_LEARN_PROB = 0.05

STEP_COST_STUDY = -0.5
STEP_COST_BURNOUT = -2.0
STEP_COST_REST = -0.1


# ================================================================
#  Pure-Python helpers (replace numpy)
# ================================================================
def mean(lst):
    return sum(lst) / len(lst) if lst else 0.0


def std_dev(lst):
    if len(lst) < 2:
        return 0.0
    m = mean(lst)
    return math.sqrt(sum((x - m) ** 2 for x in lst) / len(lst))


def argmin(lst):
    return min(range(len(lst)), key=lambda i: lst[i])


# ================================================================
#  State Space
# ================================================================
def build_state_space():
    """Enumerate all states and build index mapping."""
    states = []
    index = {}
    idx = 0
    for km in range(K_LEVELS):
        for ks in range(K_LEVELS):
            for ke in range(K_LEVELS):
                for e in range(E_LEVELS):
                    for d in range(TOTAL_DAYS + 1):
                        s = (km, ks, ke, e, d)
                        states.append(s)
                        index[s] = idx
                        idx += 1
    return states, index


# ================================================================
#  Reward Function
# ================================================================
def terminal_reward(km, ks, ke):
    """Exam-day reward based on final knowledge levels."""
    total = km + ks + ke
    max_total = NUM_SUBJECTS * (K_LEVELS - 1)  # = 9
    base_score = 10.0 * total / max_total
    balance_bonus = 2.0 * min(km, ks, ke) / (K_LEVELS - 1)
    imbalance_penalty = -1.5 * std_dev([km, ks, ke])
    return base_score + balance_bonus + imbalance_penalty


# ================================================================
#  Transition Model
# ================================================================
def _learning_prob(energy, k):
    """Probability of knowledge increase when studying with given energy."""
    return ENERGY_LEARNING_FACTOR[energy] * (1.0 - 0.2 * k)


def _knowledge_transitions_studied(energy, k):
    """Transitions for the subject being actively studied."""
    if energy >= 1:
        p = _learning_prob(energy, k)
        if k < K_LEVELS - 1:
            return [(k + 1, p), (k, 1.0 - p)]
        return [(k, 1.0)]
    # Exhausted — high risk of forgetting, tiny chance of learning
    if k > 0 and k < K_LEVELS - 1:
        return [(k + 1, BURNOUT_LEARN_PROB),
                (k, 1.0 - BURNOUT_LEARN_PROB - BURNOUT_FORGET_PROB),
                (k - 1, BURNOUT_FORGET_PROB)]
    elif k == 0:
        return [(1, BURNOUT_LEARN_PROB), (0, 1.0 - BURNOUT_LEARN_PROB)]
    else:  # k == K_LEVELS - 1
        return [(k, 1.0 - BURNOUT_FORGET_PROB), (k - 1, BURNOUT_FORGET_PROB)]


def _knowledge_transitions_other(k, forget_prob):
    """Transitions for a subject NOT being studied (passive forgetting)."""
    if k > 0:
        return [(k, 1.0 - forget_prob), (k - 1, forget_prob)]
    return [(0, 1.0)]


def _energy_transitions_study(energy):
    """Energy transitions after a study session."""
    if energy > 0:
        return [(energy - 1, ENERGY_DROP_PROB), (energy, 1.0 - ENERGY_DROP_PROB)]
    return [(0, 1.0)]


def _energy_transitions_rest(energy):
    """Energy transitions after resting."""
    if energy < E_LEVELS - 1:
        return [(energy + 1, ENERGY_RECOVERY_PROB), (energy, 1.0 - ENERGY_RECOVERY_PROB)]
    return [(energy, 1.0)]


def build_transition_model(states, index):
    """
    Build full transition model.
    T[s_idx][a] = list of (probability, next_s_idx, reward)
    """
    n = len(states)
    T = [None] * n

    for si, state in enumerate(states):
        km, ks, ke, energy, day = state
        T[si] = [None] * NUM_ACTIONS

        # Terminal states: self-loop with zero reward
        if day == 0:
            for a in range(NUM_ACTIONS):
                T[si][a] = [(1.0, si, 0.0)]
            continue

        knowledge = [km, ks, ke]
        new_day = day - 1

        for a in range(NUM_ACTIONS):
            outcomes = {}  # next_state_tuple -> accumulated probability

            if a < NUM_SUBJECTS:
                # ── Study action ──
                subj = a
                step_r = STEP_COST_STUDY if energy >= 1 else STEP_COST_BURNOUT

                studied_t = _knowledge_transitions_studied(energy, knowledge[subj])
                others = [j for j in range(NUM_SUBJECTS) if j != subj]
                other_t = [_knowledge_transitions_other(knowledge[j], FORGETTING_PROB_STUDY)
                           for j in others]
                energy_t = _energy_transitions_study(energy)

                for sk, sp in studied_t:
                    for o0k, o0p in other_t[0]:
                        for o1k, o1p in other_t[1]:
                            for ek, ep in energy_t:
                                prob = sp * o0p * o1p * ep
                                if prob < 1e-15:
                                    continue
                                nk = list(knowledge)
                                nk[subj] = sk
                                nk[others[0]] = o0k
                                nk[others[1]] = o1k
                                ns = (nk[0], nk[1], nk[2], ek, new_day)
                                outcomes[ns] = outcomes.get(ns, 0.0) + prob
            else:
                # ── Rest action ──
                step_r = STEP_COST_REST
                all_t = [_knowledge_transitions_other(knowledge[j], FORGETTING_PROB_REST)
                         for j in range(NUM_SUBJECTS)]
                energy_t = _energy_transitions_rest(energy)

                for k0, p0 in all_t[0]:
                    for k1, p1 in all_t[1]:
                        for k2, p2 in all_t[2]:
                            for ek, ep in energy_t:
                                prob = p0 * p1 * p2 * ep
                                if prob < 1e-15:
                                    continue
                                ns = (k0, k1, k2, ek, new_day)
                                outcomes[ns] = outcomes.get(ns, 0.0) + prob

            trans = []
            for ns, prob in outcomes.items():
                reward = step_r
                if new_day == 0:
                    reward += terminal_reward(ns[0], ns[1], ns[2])
                trans.append((prob, index[ns], reward))
            T[si][a] = trans

    return T


# ================================================================
#  Policy Iteration (from scratch)
# ================================================================
def policy_evaluation(policy, T, states, gamma, theta=1e-8, max_iter=2000):
    """Iterative policy evaluation: solve V^π."""
    n = len(states)
    V = [0.0] * n

    # Initialize terminal state values
    for i, s in enumerate(states):
        if s[4] == 0:
            V[i] = terminal_reward(s[0], s[1], s[2])

    for it in range(1, max_iter + 1):
        delta = 0.0
        for si, s in enumerate(states):
            if s[4] == 0:
                continue
            a = policy[si]
            v_new = 0.0
            for p, ns, r in T[si][a]:
                v_new += p * (r + gamma * V[ns])
            diff = abs(V[si] - v_new)
            if diff > delta:
                delta = diff
            V[si] = v_new
        if delta < theta:
            return V, it
    return V, max_iter


def policy_improvement(V, T, states, gamma):
    """Greedy policy improvement with respect to V."""
    n = len(states)
    policy = [0] * n
    for si, s in enumerate(states):
        if s[4] == 0:
            continue
        best_a, best_v = 0, float("-inf")
        for a in range(NUM_ACTIONS):
            q = 0.0
            for p, ns, r in T[si][a]:
                q += p * (r + gamma * V[ns])
            if q > best_v:
                best_v = q
                best_a = a
        policy[si] = best_a
    return policy


def policy_iteration(T, states, gamma=GAMMA):
    """Run policy iteration until convergence. Returns (policy, V, history)."""
    n = len(states)

    # Heuristic initial policy: study weakest subject; rest when exhausted
    policy = [0] * n
    for i, s in enumerate(states):
        km, ks, ke, energy, day = s
        if energy == 0:
            policy[i] = 3  # rest
        else:
            policy[i] = argmin([km, ks, ke])

    history = {"eval_iters": [], "policy_changes": [], "values": []}
    iteration = 0

    while True:
        iteration += 1

        # Policy Evaluation
        V, ev_its = policy_evaluation(policy, T, states, gamma)
        history["eval_iters"].append(ev_its)
        history["values"].append(V[:])

        # Policy Improvement
        new_policy = policy_improvement(V, T, states, gamma)
        n_changes = sum(1 for i in range(n) if new_policy[i] != policy[i])
        history["policy_changes"].append(n_changes)
        print(f"  Iter {iteration}: eval sweeps={ev_its}, policy changes={n_changes}")

        if n_changes == 0:
            print(f"  -> Converged after {iteration} iterations")
            break
        policy = new_policy

    history["total_iterations"] = iteration
    return policy, V, history


# ================================================================
#  Value Iteration (for validation)
# ================================================================
def value_iteration(T, states, gamma=GAMMA, theta=1e-8, max_iter=5000):
    """Standard value iteration — used to validate policy iteration result."""
    n = len(states)
    V = [0.0] * n
    for i, s in enumerate(states):
        if s[4] == 0:
            V[i] = terminal_reward(s[0], s[1], s[2])

    for it in range(1, max_iter + 1):
        delta = 0.0
        for si, s in enumerate(states):
            if s[4] == 0:
                continue
            best_v = float("-inf")
            for a in range(NUM_ACTIONS):
                q = 0.0
                for p, ns, r in T[si][a]:
                    q += p * (r + gamma * V[ns])
                if q > best_v:
                    best_v = q
            diff = abs(V[si] - best_v)
            if diff > delta:
                delta = diff
            V[si] = best_v
        if delta < theta:
            print(f"  Value iteration converged in {it} sweeps")
            break

    policy = [0] * n
    for si, s in enumerate(states):
        if s[4] == 0:
            continue
        best_a, best_v = 0, float("-inf")
        for a in range(NUM_ACTIONS):
            q = 0.0
            for p, ns, r in T[si][a]:
                q += p * (r + gamma * V[ns])
            if q > best_v:
                best_v = q
                best_a = a
        policy[si] = best_a
    return policy, V


# ================================================================
#  Simulation
# ================================================================
def simulate_episode(policy, T, states, index, start, rng=None):
    """Simulate one episode following the given policy from start state."""
    if rng is None:
        rng = random.Random()
    trajectory = []
    s = start
    si = index[s]
    total_r = 0.0

    while s[4] > 0:
        a = policy[si]
        trans = T[si][a]
        probs = [t[0] for t in trans]
        # Weighted random choice
        r_val = rng.random()
        cumulative = 0.0
        choice = 0
        for idx_t, p in enumerate(probs):
            cumulative += p
            if r_val <= cumulative:
                choice = idx_t
                break

        _, nsi, reward = trans[choice]
        trajectory.append({"state": s, "action": ACTIONS[a], "reward": round(reward, 4)})
        total_r += reward

        s = states[nsi]
        si = nsi

    tr = terminal_reward(s[0], s[1], s[2])
    trajectory.append({"state": s, "action": "Exam", "reward": round(tr, 4)})
    total_r += tr
    return trajectory, total_r


# ================================================================
#  Baseline Policies
# ================================================================
def random_policy(states, seed=0):
    rng = random.Random(seed)
    return [rng.randint(0, NUM_ACTIONS - 1) for _ in states]


def round_robin_policy(states):
    return [3 if s[3] == 0 else (s[4] % NUM_SUBJECTS) for s in states]


def weakest_first_policy(states):
    return [3 if s[3] == 0 else argmin([s[0], s[1], s[2]]) for s in states]


def always_math_policy(states):
    return [3 if s[3] == 0 else 0 for s in states]


# ================================================================
#  Experiments
# ================================================================
def evaluate_by_simulation(policy, T, states, index, start, n=1000, seed=42):
    """Run n simulations and return rewards and final knowledge arrays."""
    rng = random.Random(seed)
    rewards = []
    finals = []
    for _ in range(n):
        traj, r = simulate_episode(policy, T, states, index, start, rng)
        rewards.append(r)
        fs = traj[-1]["state"]
        finals.append([fs[0], fs[1], fs[2]])
    return rewards, finals


def run_all_experiments(optimal_policy, T, states, index, V):
    """Run experiments across diverse starting scenarios."""
    scenarios = {
        "Beginner, Full Energy (0,0,0) E=2":    (0, 0, 0, 2, TOTAL_DAYS),
        "Beginner, Low Energy (0,0,0) E=0":      (0, 0, 0, 0, TOTAL_DAYS),
        "Weak Math (0,2,2) E=2":                  (0, 2, 2, 2, TOTAL_DAYS),
        "Weak Science (2,0,2) E=2":               (2, 0, 2, 2, TOTAL_DAYS),
        "Advanced Student (2,2,2) E=2":           (2, 2, 2, 2, TOTAL_DAYS),
        "Unbalanced (3,0,1) E=1":                 (3, 0, 1, 1, TOTAL_DAYS),
    }

    results = {}
    for name, start in scenarios.items():
        rewards, finals = evaluate_by_simulation(
            optimal_policy, T, states, index, start, n=1000
        )
        traj, _ = simulate_episode(
            optimal_policy, T, states, index, start, rng=random.Random(0)
        )
        mean_k = [mean([f[j] for f in finals]) for j in range(NUM_SUBJECTS)]
        total_ks = [sum(f) for f in finals]
        results[name] = {
            "start": start,
            "mean_reward": round(mean(rewards), 4),
            "std_reward": round(std_dev(rewards), 4),
            "mean_knowledge": [round(x, 4) for x in mean_k],
            "mean_total_k": round(mean(total_ks), 4),
            "trajectory": traj,
        }
    return results, scenarios


# ================================================================
#  Main
# ================================================================
def main():
    print("=" * 64)
    print("  Personalized Study Schedule - MDP with Policy Iteration")
    print("=" * 64)

    # 1. Build state space
    print("\n[1] Building state space ...")
    states, index = build_state_space()
    n_states = len(states)
    n_terminal = sum(1 for s in states if s[4] == 0)
    print(f"    States: {n_states}  (terminal: {n_terminal})")

    # 2. Build transition model
    print("\n[2] Building transition model ...")
    t0 = time.time()
    T = build_transition_model(states, index)
    build_time = time.time() - t0
    print(f"    Done in {build_time:.1f}s")

    # Verify: all transition probabilities sum to 1
    for si in range(n_states):
        for a in range(NUM_ACTIONS):
            psum = sum(t[0] for t in T[si][a])
            assert abs(psum - 1.0) < 1e-6, f"P sum={psum} at s={si}, a={a}"
    print("    Transition probabilities verified (all sum to 1.0)")

    # 3. Policy Iteration
    print("\n[3] Policy Iteration ...")
    t0 = time.time()
    opt_policy, V, pi_history = policy_iteration(T, states, GAMMA)
    pi_time = time.time() - t0
    print(f"    Total time: {pi_time:.2f}s")

    # 4. Value Iteration (validation)
    print("\n[4] Value Iteration (validation) ...")
    vi_policy, V_vi = value_iteration(T, states, GAMMA)
    n_agree = sum(1 for i in range(n_states) if opt_policy[i] == vi_policy[i])
    agreement = 100.0 * n_agree / n_states
    v_diff = max(abs(V[i] - V_vi[i]) for i in range(n_states))
    print(f"    Policy agreement: {agreement:.1f}%")
    print(f"    Max value diff:   {v_diff:.8f}")

    # 5. Sample optimal actions
    print("\n[5] Sample optimal actions:")
    samples = [
        (0, 0, 0, 2, 7), (0, 0, 0, 1, 5), (0, 0, 0, 0, 7),
        (1, 1, 1, 2, 5), (2, 0, 1, 2, 3), (2, 2, 0, 1, 2),
        (3, 3, 3, 2, 1), (1, 1, 1, 0, 4), (0, 3, 3, 1, 3),
    ]
    print(f"    {'State':<35s} {'Action':<18s} {'Value':>8s}")
    print(f"    {'-'*63}")
    for s in samples:
        si = index[s]
        a = opt_policy[si]
        v = V[si]
        state_str = f"K=({s[0]},{s[1]},{s[2]}) E={E_LABELS[s[3]]:<10s} Day={s[4]}"
        print(f"    {state_str:<35s} {ACTIONS[a]:<18s} {v:>8.3f}")

    # 6. Scenario experiments
    print("\n[6] Scenario experiments (1000 simulations each) ...")
    results, scenarios = run_all_experiments(opt_policy, T, states, index, V)
    for name, res in results.items():
        mk = res["mean_knowledge"]
        print(f"\n    {name}:")
        print(f"      Reward: {res['mean_reward']:.2f} +/- {res['std_reward']:.2f}")
        print(f"      Final K: Math={mk[0]:.2f}  Sci={mk[1]:.2f}  Eng={mk[2]:.2f}")

    # 7. Policy comparison
    print("\n[7] Policy comparison (start=(0,0,0) E=2, 1000 sims) ...")
    start = (0, 0, 0, 2, TOTAL_DAYS)
    policies = {
        "Optimal (Policy Iter.)": opt_policy,
        "Weakest-First Heuristic": weakest_first_policy(states),
        "Round-Robin":             round_robin_policy(states),
        "Always-Math":             always_math_policy(states),
        "Random":                  random_policy(states),
    }
    comparison = {}
    print(f"\n    {'Policy':<30s} {'Mean Reward':>12s} {'Std':>8s} {'Total K':>9s}")
    print(f"    {'-'*61}")
    for name, pol in policies.items():
        rewards, finals = evaluate_by_simulation(pol, T, states, index, start, n=1000)
        mean_r = mean(rewards)
        std_r = std_dev(rewards)
        total_ks = [sum(f) for f in finals]
        mean_tk = mean(total_ks)
        comparison[name] = {
            "mean": round(mean_r, 4),
            "std": round(std_r, 4),
            "mean_total_k": round(mean_tk, 4),
        }
        print(f"    {name:<30s} {mean_r:>12.2f} {std_r:>8.2f} {mean_tk:>9.2f}")

    # 8. Sample trajectory
    print("\n[8] Sample trajectory (Beginner, Full Energy):")
    traj = results["Beginner, Full Energy (0,0,0) E=2"]["trajectory"]
    print(f"    {'Day':>4s} | {'Knowledge':>15s} | {'Energy':>10s} | {'Action':<16s} | {'Reward':>7s}")
    print(f"    {'-'*62}")
    for step in traj:
        s = step["state"]
        print(f"    {s[4]:>4d} | ({s[0]},{s[1]},{s[2]}){' ':>9s} | {E_LABELS[s[3]]:>10s} | "
              f"{step['action']:<16s} | {step['reward']:>+7.2f}")

    # 9. Save results as JSON for visualization
    os.makedirs("output", exist_ok=True)

    # Convert policy and V to serializable form
    save_data = {
        "n_states": n_states,
        "n_terminal": n_terminal,
        "gamma": GAMMA,
        "pi_time": round(pi_time, 4),
        "build_time": round(build_time, 4),
        "pi_history": {
            "total_iterations": pi_history["total_iterations"],
            "eval_iters": pi_history["eval_iters"],
            "policy_changes": pi_history["policy_changes"],
        },
        "comparison": comparison,
        "results": {
            name: {
                "start": res["start"],
                "mean_reward": res["mean_reward"],
                "std_reward": res["std_reward"],
                "mean_knowledge": res["mean_knowledge"],
                "mean_total_k": res["mean_total_k"],
                "trajectory": [
                    {"state": list(step["state"]), "action": step["action"],
                     "reward": step["reward"]}
                    for step in res["trajectory"]
                ],
            }
            for name, res in results.items()
        },
    }

    # Save policy heatmap data: for each (k_balanced, energy, day) -> action
    policy_map = {}
    for km in range(K_LEVELS):
        for ks in range(K_LEVELS):
            for ke in range(K_LEVELS):
                for e in range(E_LEVELS):
                    for d in range(1, TOTAL_DAYS + 1):
                        s = (km, ks, ke, e, d)
                        si = index[s]
                        key = f"{km},{ks},{ke},{e},{d}"
                        policy_map[key] = {
                            "action": opt_policy[si],
                            "value": round(V[si], 4),
                        }
    save_data["policy_map"] = policy_map

    with open("output/mdp_results.json", "w") as f:
        json.dump(save_data, f, indent=2)
    print("\n    -> Saved results to output/mdp_results.json")

    print("\n" + "=" * 64)
    print("  Run:  python visualize.py  to generate presentation figures")
    print("  (requires: pip install numpy matplotlib)")
    print("=" * 64)

    return opt_policy, V, pi_history, results, comparison


if __name__ == "__main__":
    main()
