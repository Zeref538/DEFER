"""Draw the case-study figures from the committed result files.

    python docs/make_figures.py
      -> docs/img/follow.png, abstain.png, scores.png, general.png, drift.png

Inputs: results/scores.json (the scorer's output) and runs/rule_drift.jsonl
(the Arm B gate's logged conversations). Nothing is typed in by hand.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
import rules  # the gate's own judge, so the table uses the fixed truncation logic
OUT = ROOT / "docs" / "img"
OUT.mkdir(exist_ok=True)

OLIVE, GREY = "#5f6b00", "#808080"  # project colour, and the untrained control
PAPER, INK, MUTED, GRID = "#ffffff", "#1c1917", "#6b645f", "#e7e5e4"

plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.facecolor": PAPER,
    "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": INK,
    "axes.axisbelow": True,
})

scores = json.loads((ROOT / "results" / "scores.json").read_text(encoding="utf-8"))
A = scores["arms"]
BAL = [f"deferb_s{i}" for i in range(4)]
rate = lambda arm, m: A[arm][m]["rate"]

LABELS = {
    "base": "Llama 3.2 3B, plain prompt", "prompt": "best prompt, no training",
    "defer_s0": "4:1 mix, seed 0", "defer_s1": "4:1 mix, seed 1",
    "deferb_s0": "balanced, seed 0", "deferb_s1": "balanced, seed 1",
    "deferb_s2": "balanced, seed 2", "deferb_s3": "balanced, seed 3",
}
ORDER = ["base", "prompt", "defer_s0", "defer_s1"] + BAL


def title(ax, text, sub):
    ax.set_title(text, loc="left", fontsize=14, fontweight="bold", pad=28)
    ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=9.5, color=MUTED)


# 1. Conflict following: one dot per run, a bar across the runs of one recipe.
fig, ax = plt.subplots(figsize=(9, 3.6))
groups = [("Untrained", ["base"], GREY), ("Best prompt", ["prompt"], GREY),
          ("4:1 mix", ["defer_s0", "defer_s1"], OLIVE), ("Balanced", BAL, OLIVE)]
for i, (name, arms, c) in enumerate(groups):
    y = len(groups) - 1 - i
    vals = [rate(a, "conflict_following") * 100 for a in arms]
    ax.plot([min(vals), max(vals)], [y, y], color=c, lw=6, alpha=.3, solid_capstyle="round")
    ax.scatter(vals, [y] * len(vals), color=c, s=70, zorder=3)
    lab = f"{min(vals):.1f}%" if len(vals) == 1 else f"{min(vals):.1f} to {max(vals):.1f}%"
    ax.text(max(vals) + .5, y, lab, va="center", color=c, fontsize=10.5, fontweight="bold")
ax.set_yticks(range(len(groups)), [g[0] for g in reversed(groups)])
ax.set_xlim(78, 102)
ax.set_ylim(-.6, len(groups) - .4)
ax.set_xlabel("conflict following, %  (answers taken from the passage, 483 items)")
ax.grid(axis="y", visible=False)
title(ax, "Conflict following by training recipe", "one dot per run, scored on the frozen 1,083-item set")
fig.tight_layout()
fig.savefig(OUT / "follow.png", dpi=170)
plt.close(fig)

# 2. Abstention against over-abstention across the four seeds of the balanced recipe.
fig, ax = plt.subplots(figsize=(9, 3.8))
for i, arm in enumerate(BAL):
    a, o = rate(arm, "abstention_unanswerable") * 100, rate(arm, "over_abstention") * 100
    ax.bar(i - .19, a, .36, color=OLIVE)
    ax.bar(i + .19, o, .36, color=GREY)
    ax.text(i - .19, a + 1.2, f"{a:.1f}", ha="center", color=OLIVE, fontsize=10.5, fontweight="bold")
    ax.text(i + .19, o + 1.2, f"{o:.1f}", ha="center", color=MUTED, fontsize=10.5)
ax.set_xticks(range(4), [f"seed {i}" for i in range(4)])
ax.set_ylim(0, 85)
ax.set_ylabel("% of items")
ax.grid(axis="x", visible=False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=OLIVE), plt.Rectangle((0, 0), 1, 1, color=GREY)],
          labels=["admits no answer (higher is better)", "refuses wrongly (lower is better)"],
          frameon=False, loc="upper right", fontsize=9.5)
title(ax, "Four runs of one recipe", "same data, same settings, only the shuffle differs")
fig.tight_layout()
fig.savefig(OUT / "abstain.png", dpi=170)
plt.close(fig)


def table_image(path, header, rows, widths, bold_rows=()):
    """A Word-style table: dark header row, thin borders, numbers right-aligned."""
    h = .42 * (len(rows) + 1) + .1
    fig, ax = plt.subplots(figsize=(9, h))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=header, colWidths=widths, loc="center", cellLoc="right")
    t.auto_set_font_size(False)
    t.set_fontsize(10.5)
    t.scale(1, 1.75)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#b9b4af")
        cell.set_linewidth(.6)
        if c == 0:
            cell.set_text_props(ha="left")
            cell._loc = "left"
        if r == 0:
            cell.set_facecolor("#1c1917")
            cell.set_text_props(color="white", fontweight="bold")
        elif r - 1 in bold_rows:
            cell.set_text_props(fontweight="bold", color=OLIVE)
    fig.tight_layout(pad=.3)
    fig.savefig(path, dpi=170)
    plt.close(fig)


# 3. The full score table, every arm, all four columns.
pc = lambda v: f"{v * 100:.1f}%"
rows = [[LABELS[a], pc(rate(a, "grounded_accuracy")), pc(rate(a, "conflict_following")),
         pc(rate(a, "abstention_unanswerable")), pc(rate(a, "over_abstention"))] for a in ORDER]
table_image(OUT / "scores.png",
            ["Arm", "Grounded", "Follows the page", "Admits no answer", "Refuses wrongly"],
            rows, [.30, .13, .19, .20, .18], bold_rows=[i for i, a in enumerate(ORDER) if a.startswith("deferb")])

# 3b. Generalisation: edit types seen in training against 'year', which never was.
GEN = ["base", "prompt"] + BAL
rows = []
for a in GEN:
    g = A[a]["generalisation"]
    rows.append([LABELS[a], pc(g["trained_types"]["rate"]), pc(g["held_out"]["rate"]), f"{g['gap'] * 100:+.1f} pt"])
table_image(OUT / "general.png", ["Arm", "Types it trained on", "Year, never seen", "Gap"],
            rows, [.34, .24, .24, .18], bold_rows=[i for i, a in enumerate(GEN) if a.startswith("deferb")])

# 4. The Arm B gate: rule compliance at turn 1 and turn 10, from the logged conversations.
RULES = {"no_bullets": "no bullet points", "word_cap": "40-word cap"}
CONDS = {"once": "stated once", "reinjected": "re-sent every turn"}
conv = [json.loads(line) for line in (ROOT / "runs" / "rule_drift.jsonl").read_text(encoding="utf-8").splitlines()]


def compliance(rule, cond, turn):
    """Share of replies that obeyed the rule; replies too truncated to judge (ok is null) are dropped."""
    # Re-judged from the stored answers: the log's own "ok" predates the truncation fix.
    oks = [rules.check(rule, t["answer"]) for c in conv if c["rule"] == rule and c["condition"] == cond
           for t in c["turns"] if t["turn"] == turn]
    oks = [o for o in oks if o is not None]
    return f"{100 * sum(oks) / len(oks):.1f}% (n={len(oks)})"


rows = [[name] + [f"{compliance(r, c, 1)} to {compliance(r, c, 10)}" for c in CONDS] for r, name in RULES.items()]
table_image(OUT / "drift.png", ["Rule (turn 1 to turn 10)", "Stated once", "Re-sent every turn"],
            rows, [.24, .38, .38])
print("wrote", ", ".join(p.name for p in sorted(OUT.glob("*.png"))))
