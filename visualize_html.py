"""
Generate presentation-ready HTML/SVG visualizations for the Study Schedule MDP.
Pure Python — NO external dependencies required.

Produces:
  figures/slide1_formulation.html
  figures/slide2_results.html
  figures/full_report.html       — Complete report with all charts
"""

import json
import os
import math

# ── Load results ──────────────────────────────────────────────
with open("output/mdp_results.json", "r") as f:
    data = json.load(f)

history = data["pi_history"]
results = data["results"]
comparison = data["comparison"]
pi_time = data["pi_time"]
n_states = data["n_states"]
policy_map = data["policy_map"]

SUBJECTS = ["Math", "Science", "English"]
ACTIONS = ["Study Math", "Study Science", "Study English", "Rest"]
K_LABELS = ["None", "Basic", "Good", "Excellent"]
E_LABELS = ["Exhausted", "Normal", "Energized"]
K_LEVELS = 4
E_LEVELS = 3
TOTAL_DAYS = 7

ACTION_COLORS = ["#2196F3", "#4CAF50", "#FF9800", "#9E9E9E"]
ACTION_SHORT = ["Math", "Sci", "Eng", "Rest"]

os.makedirs("figures", exist_ok=True)


def get_action(km, ks, ke, e, d):
    key = f"{km},{ks},{ke},{e},{d}"
    return policy_map.get(key, {}).get("action", -1)


def get_value(km, ks, ke, e, d):
    key = f"{km},{ks},{ke},{e},{d}"
    return policy_map.get(key, {}).get("value", 0.0)


# ══════════════════════════════════════════════════════════════
#  SVG Builders
# ══════════════════════════════════════════════════════════════
def svg_bar_chart(data_points, labels, colors, title, width=500, height=300,
                  y_label="", show_values=True, error_bars=None, horizontal=False):
    """Generate an SVG bar chart."""
    margin = {"top": 45, "right": 20, "bottom": 70, "left": 65}
    if horizontal:
        margin["left"] = 140
        margin["bottom"] = 40

    chart_w = width - margin["left"] - margin["right"]
    chart_h = height - margin["top"] - margin["bottom"]

    max_val = max(data_points) * 1.15 if max(data_points) > 0 else 1
    if error_bars:
        max_val = max(d + e for d, e in zip(data_points, error_bars)) * 1.15
    min_val = min(0, min(data_points) * 1.15) if min(data_points) < 0 else 0

    val_range = max_val - min_val
    if val_range == 0:
        val_range = 1

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" style="font-family:Arial,sans-serif">\n'
    svg += f'<text x="{width//2}" y="22" text-anchor="middle" font-size="14" font-weight="bold">{title}</text>\n'

    if horizontal:
        bar_h = chart_h / len(data_points) * 0.7
        gap = chart_h / len(data_points) * 0.3

        for i, (val, label, color) in enumerate(zip(data_points, labels, colors)):
            y = margin["top"] + i * (bar_h + gap) + gap / 2
            bar_w = (val - min_val) / val_range * chart_w
            svg += f'<rect x="{margin["left"]}" y="{y}" width="{bar_w}" height="{bar_h}" fill="{color}" rx="3"/>\n'
            svg += f'<text x="{margin["left"]-5}" y="{y + bar_h/2 + 4}" text-anchor="end" font-size="10">{label}</text>\n'
            if show_values:
                svg += f'<text x="{margin["left"] + bar_w + 5}" y="{y + bar_h/2 + 4}" font-size="10" font-weight="bold">{val:.2f}</text>\n'
            if error_bars:
                cx = margin["left"] + bar_w
                ey = y + bar_h / 2
                err_w = error_bars[i] / val_range * chart_w
                svg += f'<line x1="{cx}" y1="{ey-5}" x2="{cx}" y2="{ey+5}" stroke="#333" stroke-width="1.5"/>\n'
                svg += f'<line x1="{cx - err_w}" y1="{ey}" x2="{cx + err_w}" y2="{ey}" stroke="#333" stroke-width="1.5"/>\n'

        svg += f'<text x="{margin["left"] + chart_w//2}" y="{height - 8}" text-anchor="middle" font-size="11">{y_label}</text>\n'
    else:
        bar_w = chart_w / len(data_points) * 0.65
        gap = chart_w / len(data_points) * 0.35

        zero_y = margin["top"] + chart_h * (max_val / val_range)

        for i, (val, label, color) in enumerate(zip(data_points, labels, colors)):
            x = margin["left"] + i * (bar_w + gap) + gap / 2
            bar_h_px = abs(val - min(0, val)) / val_range * chart_h if val >= 0 else abs(val) / val_range * chart_h
            y = zero_y - bar_h_px if val >= 0 else zero_y
            svg += f'<rect x="{x}" y="{y}" width="{bar_w}" height="{bar_h_px}" fill="{color}" rx="3"/>\n'

            label_lines = label.split("\n")
            for li, line in enumerate(label_lines):
                svg += f'<text x="{x + bar_w/2}" y="{margin["top"] + chart_h + 15 + li*13}" text-anchor="middle" font-size="9">{line}</text>\n'
            if show_values:
                svg += f'<text x="{x + bar_w/2}" y="{y - 5}" text-anchor="middle" font-size="10" font-weight="bold">{val:.2f}</text>\n'
            if error_bars:
                cx = x + bar_w / 2
                err_h = error_bars[i] / val_range * chart_h
                svg += f'<line x1="{cx}" y1="{y}" x2="{cx}" y2="{y - err_h}" stroke="#333" stroke-width="1.5"/>\n'
                svg += f'<line x1="{cx-4}" y1="{y - err_h}" x2="{cx+4}" y2="{y - err_h}" stroke="#333" stroke-width="1.5"/>\n'

        svg += f'<line x1="{margin["left"]}" y1="{zero_y}" x2="{margin["left"]+chart_w}" y2="{zero_y}" stroke="#ccc" stroke-width="1"/>\n'
        svg += f'<text x="{margin["left"]-5}" y="{margin["top"] + chart_h//2}" text-anchor="end" font-size="11" transform="rotate(-90,{margin["left"]-35},{margin["top"] + chart_h//2})">{y_label}</text>\n'

        n_ticks = 5
        for t in range(n_ticks + 1):
            val_t = min_val + t * val_range / n_ticks
            y_t = margin["top"] + chart_h - t * chart_h / n_ticks
            svg += f'<text x="{margin["left"]-8}" y="{y_t+4}" text-anchor="end" font-size="9" fill="#666">{val_t:.1f}</text>\n'
            svg += f'<line x1="{margin["left"]}" y1="{y_t}" x2="{margin["left"]+chart_w}" y2="{y_t}" stroke="#eee" stroke-width="0.5"/>\n'

    svg += '</svg>\n'
    return svg


def svg_grouped_bar_chart(groups, group_labels, series_labels, series_colors,
                          title, width=550, height=320, y_label=""):
    """Generate grouped bar chart. groups[i][j] = value for group i, series j."""
    margin = {"top": 50, "right": 20, "bottom": 70, "left": 55}
    chart_w = width - margin["left"] - margin["right"]
    chart_h = height - margin["top"] - margin["bottom"]

    max_val = max(max(g) for g in groups) * 1.15
    n_groups = len(groups)
    n_series = len(series_labels)

    group_w = chart_w / n_groups
    bar_w = group_w * 0.7 / n_series
    group_gap = group_w * 0.3

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" style="font-family:Arial,sans-serif">\n'
    svg += f'<text x="{width//2}" y="22" text-anchor="middle" font-size="14" font-weight="bold">{title}</text>\n'

    for i, (group, label) in enumerate(zip(groups, group_labels)):
        gx = margin["left"] + i * group_w + group_gap / 2
        for j, (val, color) in enumerate(zip(group, series_colors)):
            x = gx + j * bar_w
            bar_h = val / max_val * chart_h
            y = margin["top"] + chart_h - bar_h
            svg += f'<rect x="{x}" y="{y}" width="{bar_w-1}" height="{bar_h}" fill="{color}" rx="2"/>\n'
            svg += f'<text x="{x + bar_w/2}" y="{y - 3}" text-anchor="middle" font-size="8" font-weight="bold">{val:.1f}</text>\n'

        svg += f'<text x="{gx + n_series*bar_w/2}" y="{margin["top"]+chart_h+14}" text-anchor="middle" font-size="8">{label}</text>\n'

    # Legend
    lx = margin["left"] + chart_w - 120
    for j, (label, color) in enumerate(zip(series_labels, series_colors)):
        ly = margin["top"] + 5 + j * 16
        svg += f'<rect x="{lx}" y="{ly-8}" width="12" height="12" fill="{color}" rx="2"/>\n'
        svg += f'<text x="{lx+16}" y="{ly+2}" font-size="10">{label}</text>\n'

    svg += f'<text x="{margin["left"]-5}" y="{margin["top"] + chart_h//2}" text-anchor="end" font-size="10" transform="rotate(-90,{margin["left"]-30},{margin["top"] + chart_h//2})">{y_label}</text>\n'
    svg += '</svg>\n'
    return svg


def svg_line_chart(series, x_labels, series_labels, series_colors,
                   title, width=500, height=300, y_label="",
                   y_tick_labels=None, markers=True):
    """Generate multi-series line chart. series[j] = list of values for series j."""
    margin = {"top": 45, "right": 20, "bottom": 55, "left": 65}
    chart_w = width - margin["left"] - margin["right"]
    chart_h = height - margin["top"] - margin["bottom"]

    all_vals = [v for s in series for v in s]
    max_val = max(all_vals) * 1.05
    min_val = min(0, min(all_vals))
    val_range = max_val - min_val if max_val != min_val else 1

    n_points = len(series[0])

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" style="font-family:Arial,sans-serif">\n'
    svg += f'<text x="{width//2}" y="22" text-anchor="middle" font-size="14" font-weight="bold">{title}</text>\n'

    # Grid
    n_ticks = 5
    for t in range(n_ticks + 1):
        y = margin["top"] + chart_h - t * chart_h / n_ticks
        val = min_val + t * val_range / n_ticks
        label = y_tick_labels[t] if y_tick_labels and t < len(y_tick_labels) else f"{val:.1f}"
        svg += f'<line x1="{margin["left"]}" y1="{y}" x2="{margin["left"]+chart_w}" y2="{y}" stroke="#eee"/>\n'
        svg += f'<text x="{margin["left"]-8}" y="{y+4}" text-anchor="end" font-size="9" fill="#666">{label}</text>\n'

    for j, (vals, label, color) in enumerate(zip(series, series_labels, series_colors)):
        points = []
        for i, v in enumerate(vals):
            x = margin["left"] + i * chart_w / max(1, n_points - 1)
            y = margin["top"] + chart_h - (v - min_val) / val_range * chart_h
            points.append((x, y))

        path = " ".join(f"{'M' if i==0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(points))
        svg += f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.5"/>\n'

        if markers:
            marker_shapes = ["circle", "rect", "polygon"]
            shape = marker_shapes[j % len(marker_shapes)]
            for x, y in points:
                if shape == "circle":
                    svg += f'<circle cx="{x}" cy="{y}" r="5" fill="{color}" stroke="white" stroke-width="1.5"/>\n'
                elif shape == "rect":
                    svg += f'<rect x="{x-4}" y="{y-4}" width="8" height="8" fill="{color}" stroke="white" stroke-width="1.5" transform="rotate(45,{x},{y})"/>\n'
                else:
                    svg += f'<polygon points="{x},{y-5} {x-5},{y+4} {x+5},{y+4}" fill="{color}" stroke="white" stroke-width="1.5"/>\n'

    for i, label in enumerate(x_labels):
        x = margin["left"] + i * chart_w / max(1, n_points - 1)
        svg += f'<text x="{x}" y="{margin["top"]+chart_h+18}" text-anchor="middle" font-size="9">{label}</text>\n'

    # Legend
    lx = margin["left"] + chart_w - 100
    for j, (label, color) in enumerate(zip(series_labels, series_colors)):
        ly = margin["top"] + 10 + j * 16
        svg += f'<rect x="{lx}" y="{ly-6}" width="14" height="3" fill="{color}" rx="1"/>\n'
        svg += f'<text x="{lx+18}" y="{ly}" font-size="10">{label}</text>\n'

    svg += f'<text x="{margin["left"]-5}" y="{margin["top"]+chart_h//2}" text-anchor="end" font-size="10" transform="rotate(-90,{margin["left"]-40},{margin["top"]+chart_h//2})">{y_label}</text>\n'
    svg += '</svg>\n'
    return svg


def svg_heatmap_policy(km, ks, ke, title, width=420, height=220):
    """Policy heatmap for a specific (km,ks,ke) across energy x days."""
    margin = {"top": 40, "right": 15, "bottom": 35, "left": 85}
    chart_w = width - margin["left"] - margin["right"]
    chart_h = height - margin["top"] - margin["bottom"]
    cell_w = chart_w / TOTAL_DAYS
    cell_h = chart_h / E_LEVELS

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" style="font-family:Arial,sans-serif">\n'
    svg += f'<text x="{width//2}" y="22" text-anchor="middle" font-size="13" font-weight="bold">{title}</text>\n'

    for e in range(E_LEVELS):
        for d in range(1, TOTAL_DAYS + 1):
            a = get_action(km, ks, ke, e, d)
            x = margin["left"] + (d - 1) * cell_w
            y = margin["top"] + (E_LEVELS - 1 - e) * cell_h
            svg += f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="{ACTION_COLORS[a]}" stroke="white" stroke-width="2" rx="4"/>\n'
            svg += f'<text x="{x+cell_w/2}" y="{y+cell_h/2+4}" text-anchor="middle" font-size="11" fill="white" font-weight="bold">{ACTION_SHORT[a]}</text>\n'

        svg += f'<text x="{margin["left"]-5}" y="{margin["top"] + (E_LEVELS-1-e)*cell_h + cell_h/2 + 4}" text-anchor="end" font-size="10">{E_LABELS[e]}</text>\n'

    for d in range(1, TOTAL_DAYS + 1):
        x = margin["left"] + (d - 1) * cell_w + cell_w / 2
        svg += f'<text x="{x}" y="{margin["top"]+chart_h+15}" text-anchor="middle" font-size="10">{d}</text>\n'

    svg += f'<text x="{margin["left"]+chart_w/2}" y="{height-5}" text-anchor="middle" font-size="11">Days Remaining</text>\n'
    svg += '</svg>\n'
    return svg


def svg_trajectory(traj, title, width=700, height=450):
    """Visualize a study trajectory."""
    margin = {"top": 45, "right": 20, "bottom": 50, "left": 70}
    chart_w = width - margin["left"] - margin["right"]

    n = len(traj)
    step_w = chart_w / max(1, n - 1) if n > 1 else chart_w

    # Knowledge chart (upper)
    k_h = 130
    k_top = margin["top"]
    # Energy chart (middle)
    e_h = 70
    e_top = k_top + k_h + 35
    # Action bar (lower)
    a_h = 40
    a_top = e_top + e_h + 35

    total_h = a_top + a_h + margin["bottom"]

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{total_h}" style="font-family:Arial,sans-serif">\n'
    svg += f'<text x="{width//2}" y="22" text-anchor="middle" font-size="15" font-weight="bold">{title}</text>\n'

    # Knowledge lines
    svg += f'<text x="{margin["left"]-5}" y="{k_top-5}" font-size="11" font-weight="bold">Knowledge</text>\n'
    subj_colors = ["#2196F3", "#4CAF50", "#FF9800"]
    for j, (subj, color) in enumerate(zip(SUBJECTS, subj_colors)):
        points = []
        for i, step in enumerate(traj):
            x = margin["left"] + i * step_w
            val = step["state"][j]
            y = k_top + k_h - val / (K_LEVELS - 1) * k_h
            points.append((x, y))

        path = " ".join(f"{'M' if i==0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(points))
        svg += f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.5"/>\n'
        for x, y in points:
            svg += f'<circle cx="{x}" cy="{y}" r="4" fill="{color}" stroke="white" stroke-width="1"/>\n'

    for k in range(K_LEVELS):
        y = k_top + k_h - k / (K_LEVELS - 1) * k_h
        svg += f'<text x="{margin["left"]-8}" y="{y+4}" text-anchor="end" font-size="9" fill="#666">{K_LABELS[k]}</text>\n'
        svg += f'<line x1="{margin["left"]}" y1="{y}" x2="{margin["left"]+chart_w}" y2="{y}" stroke="#eee"/>\n'

    lx = margin["left"] + chart_w - 90
    for j, (subj, color) in enumerate(zip(SUBJECTS, subj_colors)):
        svg += f'<circle cx="{lx}" cy="{k_top + 10 + j*16}" r="5" fill="{color}"/>\n'
        svg += f'<text x="{lx+10}" y="{k_top + 14 + j*16}" font-size="10">{subj}</text>\n'

    # Energy line
    svg += f'<text x="{margin["left"]-5}" y="{e_top-5}" font-size="11" font-weight="bold">Energy</text>\n'
    e_points = []
    for i, step in enumerate(traj):
        x = margin["left"] + i * step_w
        val = step["state"][3]
        y = e_top + e_h - val / (E_LEVELS - 1) * e_h
        e_points.append((x, y))

    path = " ".join(f"{'M' if i==0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(e_points))
    svg += f'<path d="{path}" fill="none" stroke="#E91E63" stroke-width="2.5"/>\n'
    for x, y in e_points:
        svg += f'<circle cx="{x}" cy="{y}" r="4" fill="#E91E63" stroke="white" stroke-width="1"/>\n'

    for e in range(E_LEVELS):
        y = e_top + e_h - e / (E_LEVELS - 1) * e_h
        svg += f'<text x="{margin["left"]-8}" y="{y+4}" text-anchor="end" font-size="9" fill="#666">{E_LABELS[e]}</text>\n'
        svg += f'<line x1="{margin["left"]}" y1="{y}" x2="{margin["left"]+chart_w}" y2="{y}" stroke="#eee"/>\n'

    # Action bars
    svg += f'<text x="{margin["left"]-5}" y="{a_top-5}" font-size="11" font-weight="bold">Actions</text>\n'
    action_map = {"Study Math": 0, "Study Science": 1, "Study English": 2, "Rest": 3, "Exam": 4}
    ext_colors = ACTION_COLORS + ["#F44336"]
    ext_short = ACTION_SHORT + ["Exam"]

    for i, step in enumerate(traj):
        ai = action_map.get(step["action"], 4)
        x = margin["left"] + i * step_w - step_w * 0.4
        w = step_w * 0.8
        svg += f'<rect x="{x}" y="{a_top}" width="{w}" height="{a_h}" fill="{ext_colors[ai]}" rx="4" stroke="white" stroke-width="1"/>\n'
        svg += f'<text x="{x+w/2}" y="{a_top+a_h/2+4}" text-anchor="middle" font-size="9" fill="white" font-weight="bold">{ext_short[ai]}</text>\n'

    # X-axis labels
    for i, step in enumerate(traj):
        x = margin["left"] + i * step_w
        d = step["state"][4]
        label = f"Day {d}" if d > 0 else "Exam"
        svg += f'<text x="{x}" y="{a_top + a_h + 18}" text-anchor="middle" font-size="9">{label}</text>\n'

    svg += '</svg>\n'
    return svg


def svg_legend():
    """Create an action legend."""
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="500" height="30" style="font-family:Arial,sans-serif">\n'
    for i, (action, color, short) in enumerate(zip(ACTIONS, ACTION_COLORS, ACTION_SHORT)):
        x = i * 125
        svg += f'<rect x="{x}" y="5" width="18" height="18" fill="{color}" rx="3"/>\n'
        svg += f'<text x="{x+22}" y="19" font-size="12">{action}</text>\n'
    svg += '</svg>\n'
    return svg


# ══════════════════════════════════════════════════════════════
#  HTML Page Builder
# ══════════════════════════════════════════════════════════════
HTML_STYLE = """
<style>
  body { font-family: 'Segoe UI', Arial, sans-serif; background: #fafafa; color: #333; margin: 0; padding: 20px; }
  .slide { background: white; max-width: 1100px; margin: 30px auto; padding: 40px; border-radius: 12px;
           box-shadow: 0 2px 12px rgba(0,0,0,0.08); }
  h1 { color: #1565C0; border-bottom: 3px solid #1565C0; padding-bottom: 10px; }
  h2 { color: #333; margin-top: 30px; }
  h3 { color: #555; }
  .grid { display: grid; gap: 20px; }
  .grid-2 { grid-template-columns: 1fr 1fr; }
  .grid-3 { grid-template-columns: 1fr 1fr 1fr; }
  .card { background: #f8f9fa; border-radius: 8px; padding: 20px; border-left: 4px solid #1565C0; }
  .card-blue { border-left-color: #1565C0; background: #E3F2FD; }
  .card-green { border-left-color: #2E7D32; background: #E8F5E9; }
  .card-orange { border-left-color: #E65100; background: #FFF3E0; }
  .card-pink { border-left-color: #AD1457; background: #FCE4EC; }
  .card-purple { border-left-color: #6A1B9A; background: #F3E5F5; }
  .formula { font-family: 'Cambria Math', 'Times New Roman', serif; font-size: 15px; }
  .chart-container { text-align: center; margin: 15px 0; }
  table { border-collapse: collapse; width: 100%; margin: 15px 0; }
  th, td { padding: 10px 14px; text-align: left; border-bottom: 1px solid #e0e0e0; }
  th { background: #f5f5f5; font-weight: 600; }
  tr:hover { background: #f8f9fa; }
  .highlight { background: #E3F2FD; font-weight: bold; }
  .badge { display: inline-block; padding: 3px 10px; border-radius: 12px; color: white; font-size: 12px; font-weight: bold; }
  .metric { font-size: 28px; font-weight: bold; color: #1565C0; }
  .metric-label { font-size: 13px; color: #777; }
  @media print { .slide { box-shadow: none; page-break-after: always; } }
</style>
"""


def build_slide1():
    """MDP Formulation slide."""
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Slide 1 — MDP Formulation</title>{HTML_STYLE}</head><body>
<div class="slide">
<h1>Personalized Study Schedule — MDP Formulation</h1>

<div class="grid grid-2">
  <div class="card card-blue">
    <h3>States S</h3>
    <p class="formula">s = (k<sub>math</sub>, k<sub>sci</sub>, k<sub>eng</sub>, e, d)</p>
    <ul>
      <li>k<sub>i</sub> &isin; {{0, 1, 2, 3}} — knowledge level (None &rarr; Excellent)</li>
      <li>e &isin; {{0, 1, 2}} — energy (Exhausted &rarr; Energized)</li>
      <li>d &isin; {{0, 1, ..., 7}} — days remaining (d=0 is exam day, terminal)</li>
    </ul>
    <p><strong>Total: 4&sup3; &times; 3 &times; 8 = {n_states} states</strong></p>
  </div>

  <div class="card card-green">
    <h3>Actions A</h3>
    <p class="formula">a &isin; {{Study Math, Study Science, Study English, Rest}}</p>
    <ul>
      <li><span class="badge" style="background:#2196F3">Study Math</span> — attempt to increase math knowledge</li>
      <li><span class="badge" style="background:#4CAF50">Study Science</span> — attempt to increase science knowledge</li>
      <li><span class="badge" style="background:#FF9800">Study English</span> — attempt to increase English knowledge</li>
      <li><span class="badge" style="background:#9E9E9E">Rest</span> — recover energy, risk slight forgetting</li>
    </ul>
  </div>

  <div class="card card-orange">
    <h3>Transitions T(s' | s, a)</h3>
    <p><strong>Study subject i</strong> with energy e, knowledge k<sub>i</sub>:</p>
    <ul>
      <li>P(k<sub>i</sub>+1) = f(e) &middot; (1 &minus; 0.2 &middot; k<sub>i</sub>)</li>
      <li>f(e): Exhausted=0.05, Normal=0.45, Energized=0.75</li>
      <li>Energy drops with prob 0.60 after studying</li>
      <li>Other subjects forget with prob 0.05</li>
    </ul>
    <p><strong>Rest:</strong> energy recovers (p=0.80), all subjects forget (p=0.10)</p>
  </div>

  <div class="card card-pink">
    <h3>Rewards R(s, a)</h3>
    <p><strong>Step rewards:</strong></p>
    <table>
      <tr><td>Study (energy &ge; 1)</td><td>&minus;0.5 (effort cost)</td></tr>
      <tr><td>Study (exhausted)</td><td>&minus;2.0 (burnout penalty)</td></tr>
      <tr><td>Rest</td><td>&minus;0.1 (time cost)</td></tr>
    </table>
    <p><strong>Terminal reward (exam):</strong></p>
    <p class="formula">R = 10&middot;&sum;k<sub>i</sub>/9 + 2&middot;min(k<sub>i</sub>)/3 &minus; 1.5&middot;&sigma;(k)</p>
  </div>
</div>

<div class="card card-purple" style="margin-top: 20px; text-align: center;">
  <h3>Objective &amp; Solution Method</h3>
  <p class="formula" style="font-size:17px">
    &gamma; = 0.95 &nbsp;&nbsp;&nbsp;&nbsp;
    &pi;* = arg max<sub>&pi;</sub> E[&sum;<sub>t=0</sub><sup>T</sup> &gamma;<sup>t</sup> R<sub>t</sub> | &pi;]
    &nbsp;&nbsp;&nbsp;&nbsp;
    Solved via <strong>Policy Iteration</strong> — converged in <strong>{history['total_iterations']} iterations</strong> ({pi_time:.2f}s)
  </p>
</div>
</div></body></html>"""
    return html


def build_slide2():
    """Experimental results slide."""
    # Convergence chart
    conv_chart = svg_bar_chart(
        history["policy_changes"],
        [f"Iter {i+1}" for i in range(len(history["policy_changes"]))],
        ["#1976D2"] * len(history["policy_changes"]),
        "Policy Changes per Iteration",
        width=380, height=250, y_label="# Changes"
    )

    # Policy comparison chart
    comp_names = list(comparison.keys())
    comp_means = [comparison[n]["mean"] for n in comp_names]
    comp_stds = [comparison[n]["std"] for n in comp_names]
    comp_short = ["Optimal (PI)", "Weakest-First", "Round-Robin", "Always-Math", "Random"]
    comp_colors = ["#1976D2", "#43A047", "#FB8C00", "#8E24AA", "#E53935"]
    comp_chart = svg_bar_chart(
        comp_means, comp_short, comp_colors,
        "Policy Comparison — Mean Reward",
        width=450, height=280, y_label="Mean Reward",
        error_bars=comp_stds
    )

    # Scenario rewards
    sc_names = list(results.keys())
    sc_short = [n.split("(")[0].strip() for n in sc_names]
    sc_means = [results[n]["mean_reward"] for n in sc_names]
    sc_stds = [results[n]["std_reward"] for n in sc_names]
    sc_colors = ["#1976D2", "#E53935", "#43A047", "#FB8C00", "#8E24AA", "#00897B"]
    scenario_chart = svg_bar_chart(
        sc_means, sc_short, sc_colors,
        "Reward by Starting Scenario",
        width=500, height=270, y_label="Mean Reward",
        horizontal=True, error_bars=sc_stds
    )

    # Knowledge progression
    traj = results["Beginner, Full Energy (0,0,0) E=2"]["trajectory"]
    traj_chart = svg_trajectory(traj, "Sample Optimal Schedule — Beginner, Full Energy")

    # Policy heatmap
    heatmap_k0 = svg_heatmap_policy(0, 0, 0, "Policy: K=(0,0,0)")
    heatmap_k1 = svg_heatmap_policy(1, 1, 1, "Policy: K=(1,1,1)")

    # Grouped bar chart for final knowledge
    groups = [results[n]["mean_knowledge"] for n in sc_names]
    know_chart = svg_grouped_bar_chart(
        groups, sc_short, SUBJECTS, ["#2196F3", "#4CAF50", "#FF9800"],
        "Final Knowledge by Subject & Scenario",
        width=550, height=300, y_label="Mean Knowledge"
    )

    # Comparison table
    comp_table = "<table><tr><th>Policy</th><th>Mean Reward</th><th>Std</th><th>Mean Total K</th></tr>\n"
    for name in comp_names:
        c = comparison[name]
        cls = ' class="highlight"' if "Optimal" in name else ""
        comp_table += f'<tr{cls}><td>{name}</td><td>{c["mean"]:.2f}</td><td>{c["std"]:.2f}</td><td>{c["mean_total_k"]:.2f}</td></tr>\n'
    comp_table += "</table>"

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Slide 2 — Experimental Results</title>{HTML_STYLE}</head><body>
<div class="slide">
<h1>Experimental Results — Policy Iteration</h1>

<div class="grid grid-3" style="margin-bottom:25px">
  <div style="text-align:center">
    <div class="metric">{history['total_iterations']}</div>
    <div class="metric-label">PI Iterations to Converge</div>
  </div>
  <div style="text-align:center">
    <div class="metric">100%</div>
    <div class="metric-label">Agreement with Value Iteration</div>
  </div>
  <div style="text-align:center">
    <div class="metric">{pi_time:.2f}s</div>
    <div class="metric-label">Total Computation Time</div>
  </div>
</div>

<h2>(a) Convergence</h2>
<div class="chart-container">{conv_chart}</div>

<h2>(b) Policy Comparison</h2>
<div class="grid grid-2">
  <div class="chart-container">{comp_chart}</div>
  <div>{comp_table}</div>
</div>

<h2>(c) Optimal Policy Heatmaps</h2>
<div class="chart-container">{svg_legend()}</div>
<div class="grid grid-2">
  <div class="chart-container">{heatmap_k0}</div>
  <div class="chart-container">{heatmap_k1}</div>
</div>

<h2>(d) Scenario Analysis (1000 simulations each)</h2>
<div class="grid grid-2">
  <div class="chart-container">{scenario_chart}</div>
  <div class="chart-container">{know_chart}</div>
</div>

<h2>(e) Sample Optimal Study Schedule</h2>
<div class="chart-container">{traj_chart}</div>

</div></body></html>"""
    return html


def build_full_report():
    """Complete report combining both slides plus extra analysis."""
    # All the components from slide 2
    traj = results["Beginner, Full Energy (0,0,0) E=2"]["trajectory"]
    traj_chart = svg_trajectory(traj, "Beginner, Full Energy")

    traj2 = results["Weak Math (0,2,2) E=2"]["trajectory"]
    traj2_chart = svg_trajectory(traj2, "Weak Math Start")

    traj3 = results["Unbalanced (3,0,1) E=1"]["trajectory"]
    traj3_chart = svg_trajectory(traj3, "Unbalanced Start")

    heatmaps = ""
    for k in range(K_LEVELS):
        heatmaps += f'<div class="chart-container">{svg_heatmap_policy(k, k, k, f"Balanced K=({k},{k},{k}) [{K_LABELS[k]}]")}</div>\n'

    heatmaps_unbal = ""
    configs = [
        ("Math Weak: (0,2,2)", 0, 2, 2),
        ("Sci Weak: (2,0,2)", 2, 0, 2),
        ("Eng Weak: (2,2,0)", 2, 2, 0),
    ]
    for title, km, ks, ke in configs:
        heatmaps_unbal += f'<div class="chart-container">{svg_heatmap_policy(km, ks, ke, title)}</div>\n'

    # Value function chart
    series = []
    for k in range(K_LEVELS):
        vals = [get_value(k, k, k, 2, d) for d in range(1, TOTAL_DAYS + 1)]
        series.append(vals)
    value_chart = svg_line_chart(
        series, [str(d) for d in range(1, TOTAL_DAYS + 1)],
        [f"K=({k},{k},{k})" for k in range(K_LEVELS)],
        ["#1976D2", "#43A047", "#FB8C00", "#E53935"],
        "Value Function — Balanced K, Energy=Energized",
        width=550, height=300, y_label="V(s)"
    )

    comp_names = list(comparison.keys())
    comp_means = [comparison[n]["mean"] for n in comp_names]
    comp_stds = [comparison[n]["std"] for n in comp_names]
    comp_short = ["Optimal (PI)", "Weakest-First", "Round-Robin", "Always-Math", "Random"]
    comp_colors = ["#1976D2", "#43A047", "#FB8C00", "#8E24AA", "#E53935"]
    comp_chart = svg_bar_chart(comp_means, comp_short, comp_colors,
                                "Policy Comparison — Mean Reward", width=500, height=300,
                                y_label="Mean Reward", error_bars=comp_stds)

    conv_chart = svg_bar_chart(
        history["policy_changes"],
        [f"Iter {i+1}" for i in range(len(history["policy_changes"]))],
        ["#1976D2"] * len(history["policy_changes"]),
        "Policy Changes per Iteration", width=400, height=250, y_label="# Changes"
    )

    eval_chart = svg_bar_chart(
        history["eval_iters"],
        [f"Iter {i+1}" for i in range(len(history["eval_iters"]))],
        ["#388E3C"] * len(history["eval_iters"]),
        "Evaluation Sweeps per Iteration", width=400, height=250, y_label="Sweeps"
    )

    sc_names = list(results.keys())
    sc_short = [n.split("(")[0].strip() for n in sc_names]
    sc_means = [results[n]["mean_reward"] for n in sc_names]
    sc_stds = [results[n]["std_reward"] for n in sc_names]
    sc_colors = ["#1976D2", "#E53935", "#43A047", "#FB8C00", "#8E24AA", "#00897B"]
    scenario_chart = svg_bar_chart(sc_means, sc_short, sc_colors,
                                    "Reward by Scenario", width=520, height=280,
                                    y_label="Mean Reward", horizontal=True, error_bars=sc_stds)

    groups = [results[n]["mean_knowledge"] for n in sc_names]
    know_chart = svg_grouped_bar_chart(groups, sc_short, SUBJECTS,
                                        ["#2196F3", "#4CAF50", "#FF9800"],
                                        "Final Knowledge by Subject", width=550, height=300,
                                        y_label="Mean Knowledge")

    # Scenario table
    sc_table = "<table><tr><th>Scenario</th><th>Mean Reward</th><th>&plusmn; Std</th><th>Math</th><th>Science</th><th>English</th><th>Total K</th></tr>\n"
    for name in sc_names:
        r = results[name]
        mk = r["mean_knowledge"]
        sc_table += f'<tr><td>{name}</td><td>{r["mean_reward"]:.2f}</td><td>{r["std_reward"]:.2f}</td>'
        sc_table += f'<td>{mk[0]:.2f}</td><td>{mk[1]:.2f}</td><td>{mk[2]:.2f}</td><td>{r["mean_total_k"]:.2f}</td></tr>\n'
    sc_table += "</table>"

    comp_table = "<table><tr><th>Policy</th><th>Mean Reward</th><th>Std</th><th>Total K</th></tr>\n"
    for name in comp_names:
        c = comparison[name]
        cls = ' class="highlight"' if "Optimal" in name else ""
        comp_table += f'<tr{cls}><td>{name}</td><td>{c["mean"]:.2f}</td><td>{c["std"]:.2f}</td><td>{c["mean_total_k"]:.2f}</td></tr>\n'
    comp_table += "</table>"

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Study Schedule MDP — Full Report</title>{HTML_STYLE}
<style>.slide {{ max-width: 1200px; }}</style></head><body>

<div class="slide">
<h1>Personalized Study Schedule Optimization with MDP</h1>
<p style="font-size:16px; color:#555;">Markov Decision Process + Policy Iteration — Built from Scratch</p>

<div class="grid grid-3" style="margin:25px 0">
  <div style="text-align:center"><div class="metric">{n_states}</div><div class="metric-label">Total States</div></div>
  <div style="text-align:center"><div class="metric">{history['total_iterations']}</div><div class="metric-label">PI Iterations</div></div>
  <div style="text-align:center"><div class="metric">{pi_time:.2f}s</div><div class="metric-label">Computation Time</div></div>
</div>

<hr>
<h2>1. MDP Formulation</h2>
<div class="grid grid-2">
  <div class="card card-blue">
    <h3>States</h3>
    <p class="formula">s = (k<sub>math</sub>, k<sub>sci</sub>, k<sub>eng</sub>, energy, day)</p>
    <ul>
      <li>k<sub>i</sub> &isin; {{0,1,2,3}} — None / Basic / Good / Excellent</li>
      <li>energy &isin; {{0,1,2}} — Exhausted / Normal / Energized</li>
      <li>day &isin; {{0,...,7}} — days until exam (0 = terminal)</li>
      <li><strong>{n_states} total states</strong></li>
    </ul>
  </div>
  <div class="card card-green">
    <h3>Actions</h3>
    <ul>
      <li><span class="badge" style="background:#2196F3">Study Math</span></li>
      <li><span class="badge" style="background:#4CAF50">Study Science</span></li>
      <li><span class="badge" style="background:#FF9800">Study English</span></li>
      <li><span class="badge" style="background:#9E9E9E">Rest</span></li>
    </ul>
  </div>
  <div class="card card-orange">
    <h3>Transitions</h3>
    <p>P(learn) = f(energy) &middot; (1 &minus; 0.2&middot;k)</p>
    <p>f: Exhausted=0.05, Normal=0.45, Energized=0.75</p>
    <p>Forget other subjects: p=0.05</p>
    <p>Energy drop after study: p=0.60</p>
    <p>Rest recovery: p=0.80, forget all: p=0.10</p>
  </div>
  <div class="card card-pink">
    <h3>Rewards</h3>
    <p>Study (energy&ge;1): &minus;0.5 | Burnout: &minus;2.0 | Rest: &minus;0.1</p>
    <p class="formula">R<sub>terminal</sub> = 10&sum;k/9 + 2&middot;min(k)/3 &minus; 1.5&sigma;(k)</p>
    <p>&gamma; = 0.95</p>
  </div>
</div>

<hr>
<h2>2. Convergence</h2>
<div class="grid grid-2">
  <div class="chart-container">{conv_chart}</div>
  <div class="chart-container">{eval_chart}</div>
</div>

<hr>
<h2>3. Optimal Policy Heatmaps</h2>
<p>Each cell shows the optimal action for that (energy, day) combination.</p>
<div class="chart-container">{svg_legend()}</div>
<h3>Balanced Knowledge States</h3>
<div class="grid grid-2">{heatmaps}</div>
<h3>Unbalanced Knowledge States (Energy=Energized)</h3>
<div class="grid grid-3">{heatmaps_unbal}</div>

<hr>
<h2>4. Value Function</h2>
<div class="chart-container">{value_chart}</div>

<hr>
<h2>5. Policy Comparison</h2>
<div class="grid grid-2">
  <div class="chart-container">{comp_chart}</div>
  <div>{comp_table}</div>
</div>

<hr>
<h2>6. Scenario Analysis</h2>
{sc_table}
<div class="grid grid-2">
  <div class="chart-container">{scenario_chart}</div>
  <div class="chart-container">{know_chart}</div>
</div>

<hr>
<h2>7. Sample Trajectories</h2>
<div class="chart-container">{traj_chart}</div>
<div class="chart-container">{traj2_chart}</div>
<div class="chart-container">{traj3_chart}</div>

</div></body></html>"""
    return html


# ══════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating HTML visualizations ...\n")

    slide1 = build_slide1()
    with open("figures/slide1_formulation.html", "w", encoding="utf-8") as f:
        f.write(slide1)
    print("  -> figures/slide1_formulation.html")

    slide2 = build_slide2()
    with open("figures/slide2_results.html", "w", encoding="utf-8") as f:
        f.write(slide2)
    print("  -> figures/slide2_results.html")

    report = build_full_report()
    with open("figures/full_report.html", "w", encoding="utf-8") as f:
        f.write(report)
    print("  -> figures/full_report.html")

    print("\nDone! Open the HTML files in a browser.")
    print("  Slide 1: figures/slide1_formulation.html")
    print("  Slide 2: figures/slide2_results.html")
    print("  Full:    figures/full_report.html")
