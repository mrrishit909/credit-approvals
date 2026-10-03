"""Step 6: charts.   ./venv/bin/python charts.py -> charts/00_cover.png, 01_models.png, 02_a9.png, 03_single_columns.png, 04_missing.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
R = HERE / "results"
INK, DIM, GRID, BG, BLUE, ORANGE, GRAY, GREEN = "#f2f2f0", "#8a8a87", "#1d1d1d", "#0b0b0b", "#3987e5", "#d95926", "#9a9a96", "#3aa876"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                     "axes.edgecolor": "#3a3a3a", "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 13,
                     "axes.titlelocation": "left", "axes.titlepad": 12})


def save(fig, name):
    fig.tight_layout(); fig.savefig(HERE / "charts" / name, dpi=150); plt.close(fig)


def models(ax):
    m = pd.read_csv(R / "models.csv").iloc[::-1]; y = np.arange(len(m)); rule = float(m.loc[m["model"] == "A9 rule", "accuracy_pct"].iloc[0])
    ax.barh(y, m["accuracy_pct"], color=[GRAY if mm == "always refuse" else ORANGE if mm == "A9 rule" else BLUE for mm in m["model"]], height=0.65)
    ax.errorbar(m["accuracy_pct"], y, xerr=[m["accuracy_pct"] - m["ci_lo"], m["ci_hi"] - m["accuracy_pct"]], fmt="none", ecolor=INK, elinewidth=1.2, capsize=4)
    for yi, (_, r) in zip(y, m.iterrows()):
        ax.text(1.5, yi, f"{r['accuracy_pct']:.1f}%", va="center", color=BG, fontsize=10)
    ax.axvline(rule, color=ORANGE, linestyle="--", linewidth=1)
    ax.set_yticks(y); ax.set_yticklabels(m["model"]); ax.set_xlim(0, 100); ax.set_xlabel("accuracy, 10 x 5-fold cross-validation, with 95% intervals"); ax.grid(axis="y", visible=False)
    ax.set_title("One rule on one column against five models")


def a9(ax):
    t = pd.read_csv(R / "a9_table.csv").set_index("A9").loc[["t", "f"]]; x = np.arange(2)
    ax.bar(x, t["approved"], color=GREEN, width=0.55, label="approved"); ax.bar(x, t["applications"] - t["approved"], bottom=t["approved"], color=GRAY, width=0.55, label="refused")
    for xi, (_, r) in zip(x, t.iterrows()):
        ax.text(xi, r["applications"] + 8, f"{r['approved_pct']:.0f}% approved", ha="center", color=INK, fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([f"A9 = t\n{int(t.loc['t', 'applications'])} applications", f"A9 = f\n{int(t.loc['f', 'applications'])} applications"]); ax.set_ylabel("applications"); ax.set_ylim(0, 470); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper center", ncol=2); ax.set_title("Column A9 nearly decides it")


def main():
    (HERE / "charts").mkdir(exist_ok=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 8), gridspec_kw={"width_ratios": [1.5, 1]})
    models(a); a9(b)
    for ax in (a, b):
        ax.title.set_fontsize(15)
    fig.suptitle("Who gets a credit card? 690 applications, one column does most of the work", x=0.01, ha="left", fontsize=20, color=INK, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(HERE / "charts" / "00_cover.png", dpi=100); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.8)); models(ax); save(fig, "01_models.png")
    fig, ax = plt.subplots(figsize=(7, 3.8)); a9(ax); save(fig, "02_a9.png")

    s = pd.read_csv(R / "single_feature.csv").iloc[::-1]; fig, ax = plt.subplots(figsize=(10, 3.8)); y = np.arange(len(s))
    ax.barh(y, s["accuracy_pct"], color=[ORANGE if f == "A9" else BLUE for f in s["feature"]], height=0.65)
    for yi, (_, r) in zip(y, s.iterrows()):
        ax.text(r["accuracy_pct"] + 0.8, yi, f"{r['accuracy_pct']:.1f}%", va="center", color=INK, fontsize=9)
    ax.axvline(55.5, color=DIM, linestyle="--", linewidth=1); ax.text(55.8, len(s) - 0.4, "always refuse: 55.5%", color=DIM, fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([f"{f} ({c} values)" for f, c in zip(s["feature"], s["categories"])]); ax.set_xlim(0, 100); ax.set_xlabel("accuracy using that column alone (cross-validated)"); ax.grid(axis="y", visible=False)
    ax.set_title("Each yes/no or category column on its own"); save(fig, "03_single_columns.png")

    m = pd.read_csv(R / "missing.csv").sort_values("missing"); fig, ax = plt.subplots(figsize=(10, 3.0)); y = np.arange(len(m))
    ax.barh(y, m["missing"], color=BLUE, height=0.6)
    for yi, v in zip(y, m["missing"]):
        ax.text(v + 0.2, yi, str(v), va="center", color=INK, fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(m["column"]); ax.set_xlabel("applications with a missing value"); ax.grid(axis="y", visible=False); ax.set_title("Missing values: 67 cells in 37 of the 690 applications")
    save(fig, "04_missing.png")


if __name__ == "__main__":
    main()
