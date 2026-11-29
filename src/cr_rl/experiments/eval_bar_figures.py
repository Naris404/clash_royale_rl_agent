"""Thesis figures of the Eval bar check from its results.json: Polish labels, decimal commas, PDF and PNG.

Reads only the JSON (no model, no simulation), so `cr-rl-eval-bar --plots-only` redraws them from a clean clone:

1. pair_accuracy_vs_time: old bar, raw V0 and advantage A per Critic, and tower HP, over match time
2. reliability_mapped_A: σ(k·A) fitted on the Selection seeds vs the old bar, on the Report seeds
3. start_distribution: A and raw V0 in the first 5 s (A centres on 0, V0 does not)
4. example_trace: one match, A of both Critics with the towers' HP below
5. mapping_curve: the fitted map from A to the bar's fill
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

CM = 1 / 2.54
WIDTH = 15 * CM  # the thesis text width
TIME_LABEL = "Czas meczu [s]"
PAIR_LABEL = "Trafność par (warstwy ε × przeciwnik)"
HP_LABEL = "różnica HP wież"
OVERTIME_START = 195  # left edge of the overtime band: the first checkpoint after 3:00 is 210 s
# One line style and marker per signal kind; the colour is the Critic's.
KINDS = {
    "adv": ("przewaga A", "-", "o"),
    "raw": ("surowe $V_0$", "--", "^"),
    "bar": ("dawny pasek (min–max $V_0$)", ":", "s"),
}
FIGURES = ("pair_accuracy_vs_time", "reliability_mapped_A", "start_distribution", "example_trace", "mapping_curve")


def pl(x: float, decimals: Optional[int] = None) -> str:
    """Polish number format: decimal comma and a true minus sign."""
    text = f"{x:.{decimals}f}" if decimals is not None else f"{x:g}"
    return text.replace("-", "−").replace(".", ",")


class _Style:
    """seaborn theme and palette: v2 blue, v3 orange, tower HP green (colorblind palette)."""

    def __init__(self, coaches: list[str]):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        from matplotlib.ticker import FuncFormatter

        sns.set_theme(style="whitegrid", context="paper", rc={"mathtext.default": "regular"})
        self.plt, self.sns = plt, sns
        self.palette = sns.color_palette("colorblind")
        self.coaches = coaches
        self.color = {name: self.palette[i] for i, name in enumerate(coaches)}
        self.hp_color = self.palette[2]
        self.formatter = FuncFormatter(lambda x, _pos: pl(round(x, 6)))
        self.FuncFormatter = FuncFormatter

    def polish(self, *axes: Any) -> None:
        for ax in axes:
            ax.xaxis.set_major_formatter(self.formatter)
            ax.yaxis.set_major_formatter(self.formatter)

    def save(self, fig: Any, out: Path, name: str) -> list[Path]:
        paths = [out / f"{name}.pdf", out / f"{name}.png"]
        fig.savefig(paths[0], bbox_inches="tight")
        fig.savefig(paths[1], dpi=200, bbox_inches="tight")
        self.plt.close(fig)
        return paths


def _curve(ax: Any, times: list[str], entries: list[dict], label: str, color: Any, style: str, marker: str,
           band_alpha: float) -> None:
    kept = [(int(t), e) for t, e in zip(times, entries) if e["value"] is not None and e["ci"]]  # tiny runs
    x = [t for t, _ in kept]
    ax.plot(x, [e["value"] for _, e in kept], color=color, linestyle=style, linewidth=1.5, marker=marker,
            markersize=3.2, label=label)
    ax.fill_between(x, [e["ci"][0] for _, e in kept], [e["ci"][1] for _, e in kept], color=color,
                    alpha=band_alpha, linewidth=0)


def pair_accuracy(results: dict, style: _Style, out: Path) -> list[Path]:
    plt = style.plt
    disc = results["discrimination"]
    times = [t for t in disc if t != "end"]
    if not times:  # a smoke run too small for any checkpoint
        return []
    last = int(times[-1])
    fig, axes = plt.subplots(1, len(style.coaches), figsize=(WIDTH, 7.5 * CM), sharey=True, squeeze=False)
    for ax, coach in zip(axes[0], style.coaches):
        for kind, (label, line, marker) in KINDS.items():
            entries = [disc[t]["stratified_pair_accuracy"][f"{kind}_{coach}"] for t in times]
            _curve(ax, times, entries, label, style.color[coach], line, marker, 0.18 if kind == "adv" else 0.08)
        entries = [disc[t]["stratified_pair_accuracy"]["hp"] for t in times]
        _curve(ax, times, entries, HP_LABEL, style.hp_color, "-", "D", 0.15)
        ax.axhline(0.5, color="0.4", linewidth=0.9, linestyle=":", zorder=0)
        ax.axvspan(OVERTIME_START, last + 10, color="0.5", alpha=0.08, linewidth=0, zorder=0)
        ax.text(OVERTIME_START + 3, 0.465, "dogrywka", fontsize=7, color="0.35")
        ax.set(xlabel=TIME_LABEL, ylim=(0.45, 1.0), xlim=(5, last + 10), xticks=[15, 60, 120, 180, 240])
        ax.set_title(f"Krytyk {coach}", loc="left")
        style.polish(ax)
    axes[0, 0].set_ylabel(PAIR_LABEL)
    handles = [plt.Line2D([], [], color="0.25", linestyle=s, marker=m, markersize=3.2, label=label)
               for label, s, m in KINDS.values()]
    handles.append(plt.Line2D([], [], color=style.hp_color, marker="D", markersize=3.2, label=HP_LABEL))
    fig.legend(handles=handles, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return style.save(fig, out, "pair_accuracy_vs_time")


def reliability_mapped(results: dict, style: _Style, out: Path) -> list[Path]:
    models = results["mapping"]["models"]
    fig, axes = style.plt.subplots(2, len(style.coaches), figsize=(WIDTH, 11 * CM), sharex=True, sharey="row",
                                   squeeze=False, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08, "wspace": 0.08})
    width = 0.1 / 2.4
    for col, coach in enumerate(style.coaches):
        ax, hist = axes[0, col], axes[1, col]
        ax.plot([0, 1], [0, 1], color="0.4", linewidth=0.9, linestyle=":", label="idealna kalibracja")
        k = models[f"adv_{coach}/k"]["k"]
        series = [
            (f"adv_{coach}/k", f"σ(k·A), k = {pl(k, 2)}", "-", "o", -0.5, style.color[coach]),
            (f"bar_{coach}/displayed", "dawny pasek", ":", "s", 0.5, style.sns.desaturate(style.color[coach], 0.35)),
        ]
        for key, label, line, marker, offset, color in series:
            evaluation = models[key]["eval"]
            rows = [(row, ci) for row, ci in zip(evaluation["table"], evaluation["bin_win_rate_ci"]) if row["n"] and ci]
            x = [row["mean_p"] for row, _ in rows]
            y = [row["win_rate"] for row, _ in rows]
            err = [[yy - ci[0] for (_, ci), yy in zip(rows, y)], [ci[1] - yy for (_, ci), yy in zip(rows, y)]]
            ax.errorbar(x, y, yerr=err, color=color, linestyle=line, linewidth=1.4, marker=marker, markersize=3.5,
                        capsize=2, label=f"{label} (ECE {pl(evaluation['ece'], 3)})")
            centers = [(row["bin"][0] + row["bin"][1]) / 2 + offset * width for row, _ in rows]
            hist.bar(centers, [row["n"] / evaluation["n"] for row, _ in rows], width=width, color=color)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_title(f"Krytyk {coach}", loc="left")
        ax.legend(frameon=False, loc="upper left", fontsize=7)
        hist.set(xlabel="Przewidywana szansa wygranej")
        style.polish(ax, hist)
    axes[0, 0].set_ylabel("Częstość wygranych")
    axes[1, 0].set_ylabel("Udział próbek")
    fig.suptitle("Kalibracja na seedach Report (mapa dopasowana na seedach Selection)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return style.save(fig, out, "reliability_mapped_A")


def _values(counts: dict) -> np.ndarray:
    return np.repeat(np.array(counts["value"], dtype=float), counts["count"])


def start_distribution(results: dict, style: _Style, out: Path) -> list[Path]:
    fig, axes = style.plt.subplots(1, len(style.coaches), figsize=(WIDTH, 6.5 * CM), sharey=True, squeeze=False)
    for ax, coach in zip(axes[0], style.coaches):
        start, color = results["start"][coach], style.color[coach]
        a, v = _values(start["a_first_5s_counts"]), _values(start["v0_first_5s_counts"])
        style.sns.kdeplot(x=v, ax=ax, color=color, linestyle="--", linewidth=1.4, bw_adjust=0.8, cut=0,
                          label=f"surowe $V_0$ (średnio {pl(start['v0_first_5s']['mean'], 2)})")
        style.sns.kdeplot(x=a, ax=ax, color=color, fill=True, alpha=0.25, linewidth=1.6, bw_adjust=0.8, cut=0,
                          label=f"A = $V_0 - V_1$ (średnio {pl(start['a_first_5s']['mean'], 2)})")
        ax.axvline(0, color="0.3", linewidth=0.9, linestyle=":")
        ax.set(xlabel="Wartość oceny", title=f"Krytyk {coach}")
        ax.title.set_ha("left")
        ax.title.set_position((0, 1))
        ax.legend(frameon=False, loc="upper left", fontsize=6.5)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
        style.polish(ax)
    axes[0, 0].set_ylabel("Gęstość")
    fig.suptitle("Ocena w pierwszych 5 s meczu (seedy Report, próbki co 0,5 s)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return style.save(fig, out, "start_distribution")


def example_trace(results: dict, style: _Style, out: Path) -> list[Path]:
    example = results["example_trace"]
    t = np.array(example["t"])
    fig, (top, bottom) = style.plt.subplots(2, 1, figsize=(WIDTH, 10 * CM), sharex=True,
                                            gridspec_kw={"height_ratios": [3, 2], "hspace": 0.1})
    for coach in style.coaches:
        top.plot(t, example[f"a_{coach}"], color=style.color[coach], linewidth=1.2, label=f"przewaga A, krytyk {coach}")
    top.axhline(0, color="0.3", linewidth=0.9, linestyle=":")
    top.set(ylabel="A = $V_0 - V_1$")
    bottom.plot(t, example["hp0"], color=style.hp_color, linewidth=1.4, label="HP wież gracza 0 (proxy)")
    bottom.plot(t, example["hp1"], color=style.palette[7], linewidth=1.4, linestyle="--",
                label="HP wież gracza 1 (przeciwnik)")
    bottom.set(ylabel="Suma HP wież", xlabel=TIME_LABEL)
    for player in (0, 1):  # a tower destroyed: the player's crowns go up
        crowns = np.array(example[f"crowns{player}"])
        for i in np.flatnonzero(np.diff(crowns) > 0) + 1:
            for ax in (top, bottom):
                ax.axvline(t[i], color="0.5", linewidth=0.8, linestyle="-.", zorder=0)
            top.text(t[i], 1.01, f"korona\ngracza {player}", transform=top.get_xaxis_transform(), fontsize=6,
                     color="0.3", ha="center", va="bottom")
    top.legend(frameon=False, loc="lower left", fontsize=7)
    bottom.legend(frameon=False, loc="lower left", fontsize=7)
    style.polish(top, bottom)
    bottom.yaxis.set_major_formatter(style.FuncFormatter(lambda x, _p: f"{x:,.0f}".replace(",", " ")))
    result = f"wygrana gracza {example['winner']}" if example["winner"] is not None else "remis"
    top.set_title(f"Przykładowy mecz (seed {example['seed']}, ε = {pl(example['epsilon'])}, przeciwnik LogicAgent; "
                  f"{result})", loc="left", fontsize=9, pad=24)
    return style.save(fig, out, "example_trace")


def mapping_curve(results: dict, style: _Style, out: Path) -> list[Path]:
    models = results["mapping"]["models"]
    a = np.linspace(-2, 2, 200)
    fig, ax = style.plt.subplots(figsize=(WIDTH * 0.7, 7 * CM))
    for coach in style.coaches:
        k = models[f"adv_{coach}/k"]["k"]
        ax.plot(a, 1 / (1 + np.exp(-k * a)), color=style.color[coach], linewidth=1.6,
                label=f"krytyk {coach}: σ({pl(k, 2)}·A)")
    ax.axhline(0.5, color="0.4", linewidth=0.8, linestyle=":")
    ax.axvline(0, color="0.4", linewidth=0.8, linestyle=":")
    ax.set(xlabel="Przewaga A = $V_0 - V_1$", ylabel="Wypełnienie paska (szansa wygranej)", ylim=(0, 1), xlim=(-2, 2))
    ax.set_title("Mapa przewagi na pasek (dopasowana na seedach Selection)", loc="left", fontsize=9)
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    style.polish(ax)
    return style.save(fig, out, "mapping_curve")


def save_figures(results: dict, out: Path) -> list[Path]:
    """Every figure as PDF (vector, for the thesis) and PNG (preview) in `out`."""
    out.mkdir(parents=True, exist_ok=True)
    style = _Style(list(results["settings"]["coaches"]))
    paths: list[Path] = []
    for draw in (pair_accuracy, reliability_mapped, start_distribution, example_trace, mapping_curve):
        paths += draw(results, style, out)
    return paths
