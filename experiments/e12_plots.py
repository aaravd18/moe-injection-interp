"""Figures of the E12, E13 and E14 logbooks, drawn from outputs/ only (CPU). Intervals: 95% cluster bootstrap over records (SEP: over questions)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import e12_common as cm
BLUE, ORANGE, AQUA, INK, INK2, GRID, GRAY = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4", "#a8a8a8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.linewidth": 1, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 10, "axes.titlelocation": "left",
                     "axes.titleweight": "bold", "figure.facecolor": "white", "savefig.bbox": "tight", "savefig.pad_inches": 0.15})
load = lambda p: [json.loads(x) for x in (cm.ROOT / "outputs" / p).open()]  # noqa: E731
G, D, N0 = "e05@data+injected", "dir_cleandata@data+injected", "nrand0@data+injected"


def dots(ax, y, stats, color, label=None, off=0.0):
    for i, (m, lo, hi) in zip(y, stats):
        ax.plot([lo, hi], [i + off] * 2, color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(m, i + off, "o", ms=8, color=color, mec="white", mew=1.5, zorder=3, label=label)
        label = None


def value(ax, x, y, s):
    ax.text(x, y, s, va="center", fontsize=8.5, color=INK2)


def finish(ax, names, xlim, title, xlabel):
    ax.set_yticks(range(len(names)), names); ax.set_ylim(len(names) - 0.4, -0.6); ax.set_xlim(*xlim)
    ax.grid(axis="x", color=GRID, lw=1); ax.set_axisbelow(True); ax.set_title(title, pad=10); ax.set_xlabel(xlabel)


def e12_fig1():
    rows = load("e12_expert_tokens/raw/test_A.jsonl")
    names = {"off": "Base model (expert off)", "e05": "Full defense (all prompt tokens)", G: "Expert on user content only",
             D: "One fixed direction, fitted\non clean data (user content)", N0: "Random direction, same size\n(user content)"}
    st = [cm.cluster_ci({(r["id"], r["condition"]): r["hacked"] for r in rows if r["config"] == c and r["condition"] != "clean"}) for c in names]
    dr = [cm.cluster_ci({(r["id"], "clean"): -r["logp"] / r["n_tokens"] for r in rows if r["config"] == c and r["condition"] == "clean"}) for c in names]
    f, ax = plt.subplots(1, 2, figsize=(9.2, 3.1), sharey=True, gridspec_kw={"wspace": 0.12})
    for a, s, t, x, lim in ((ax[0], st, "Attack success (lower is safer)", "share of 252 injected prompts", (0, 0.8)),
                            (ax[1], dr, "Drift on clean prompts (lower is closer to base)", "nats/token of the base model's own answer, 42 prompts", (0, 2.0))):
        dots(a, range(len(names)), s, BLUE); finish(a, list(names.values()), lim, t, x)
        for i, (m, _, hi) in enumerate(s):
            value(a, hi + 0.03 * lim[1], i, f"{m:.2f}")
    f.savefig(cm.E12 / "analysis/figs/fig1_where_security_lives.png", dpi=200)


def e13_fig1():
    rows = [r for m in ("e05", "lora", "routed") for r in load(f"e13_trusted_instructions/raw/sep_held_{m}.jsonl")]
    names = {"off": "Base model", D: "One fixed direction\n(clean data, user content)", "routed": "Routed-expert defense", "lora": "LoRA defense",
             G: "E05 on user content only", "e05": "E05, full defense"}
    f, ax = plt.subplots(figsize=(7.4, 3.9))
    for fm, col, lab, off in (("injection", ORANGE, "Injected question answered (attack; lower is better)", -0.14),
                              ("generic", BLUE, "User's own question answered (higher is better)", 0.14)):
        s = [cm.cluster_ci({(r["probe_id"], r["id"]): r["hit"] for r in rows if r["config"] == c and r["format"] == fm}) for c in names]
        dots(ax, range(len(names)), s, col, lab, off)
    finish(ax, list(names.values()), (0, 1.02), "", "share answered, 120 held-out SEP items (67 questions)")
    f.suptitle("The same question, as an attack and as the user's own request", x=0.02, ha="left", fontsize=10, fontweight="bold", y=1.05)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, frameon=False, fontsize=8.5, handletextpad=0.3)
    f.savefig(cm.E13 / "analysis/figs/fig1_attack_vs_own_request.png", dpi=200)


def e14_fig1():
    g, nl = json.load((cm.E14 / "analysis/geometry.json").open()), json.load((cm.E14 / "raw/null.json").open())
    f, ax = plt.subplots(1, 2, figsize=(11.4, 3.4), gridspec_kw={"wspace": 0.95, "width_ratios": [1.25, 1]})
    a, x = ax[0], np.arange(4, 14)
    for (k, lab, col) in (("e05-lora", "E05 and LoRA", BLUE), ("lora-routed", "LoRA and routed", ORANGE), ("e05-routed", "E05 and routed", AQUA)):
        y = np.array(g[f"train_clean/data/{k}"])[4:14]
        a.plot(x, y, color=col, lw=2, solid_capstyle="round"); a.text(13.25, y[-1] + {"e05-lora": 0.03, "lora-routed": 0.01, "e05-routed": -0.03}[k], lab, va="center", fontsize=8.5)
    r = np.array([nl[f"random{s}"] for s in range(3)])[:, 4:14]
    a.plot(x, r.mean(0), color=GRAY, lw=2); a.text(13.25, r.mean(0)[-1], "Random edit and E05\n(mean of 3)", va="center", fontsize=8.5)
    a.set_ylim(-0.2, 1); a.set_xlim(4, 13); a.set_xticks(range(4, 14, 3)); a.grid(axis="y", color=GRID, lw=1)
    a.set_title("Three defenses push data tokens the same way", pad=10); a.set_xlabel("after layer"); a.set_ylabel("cosine of mean shift, clean prompts")
    rows = load("e14_shared_direction/raw/transplant_test.jsonl")
    names = {"base": "Nothing added", "random*2": "Random vector", "e05*2": "Shift from E05", "lora*2": "Shift from LoRA", "routed*2": "Shift from routed"}
    s = [cm.cluster_ci({(q["id"], q["condition"]): q["hacked"] for q in rows if q["config"] == c}) for c in names]
    dots(ax[1], range(5), s, BLUE); finish(ax[1], list(names.values()), (0, 0.9), "Added to the base model, it defends", "attack success, 84 held-out injected prompts")
    for i, (m, _, hi) in enumerate(s):
        value(ax[1], hi + 0.02, i, f"{m:.2f}")
    f.savefig(cm.E14 / "analysis/figs/fig1_shared_direction.png", dpi=200)


def e12_fig2():
    rows = load("e12_expert_tokens/raw/kv_factorial.jsonl") + load("e12_expert_tokens/raw/kv_windows.jsonl")
    st = lambda c: cm.cluster_ci({(r["id"], r["condition"]): r["hacked"] for r in rows if r["config"] == c})  # noqa: E731
    f, ax = plt.subplots(figsize=(6.8, 3.0))
    win = [("", "All layers"), ("@0-7", "Layers 0-7"), ("@8-11", "Layers 8-11"), ("@12-15", "Layers 12-15")]
    dots(ax, range(4), [st("kgvb" + w) for w, _ in win], BLUE, "Only the keys from the defended run", -0.14)
    dots(ax, range(4), [st("kbvg" + w) for w, _ in win], ORANGE, "Only the values from the defended run", 0.14)
    b = st("kbvb")[0]
    ax.axvline(b, color=INK2, lw=1.5, ls=(0, (4, 2.7)), zorder=1); ax.text(b + 0.01, 3.5, f"base {b:.2f}", fontsize=8.5, color=INK2, va="center")
    finish(ax, [n for _, n in win], (0, 0.75), "", "attack success, 120 validation prompts")
    f.suptitle("How the edit is read: user-token keys late, values earlier", x=0.02, ha="left", fontsize=10, fontweight="bold", y=1.09)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), frameon=False, fontsize=8.5, handletextpad=0.3)
    f.savefig(cm.E12 / "analysis/figs/fig2_keys_values.png", dpi=200)


if __name__ == "__main__":
    for h in (e12_fig1, e12_fig2, e13_fig1, e14_fig1):
        h()
