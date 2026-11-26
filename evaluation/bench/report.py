"""Aggregate results: mean ± std, 95 % CI, speed-up, energy reduction, paired tests, plots.

Reads results/perf_summary.csv and results/accuracy_summary.csv and writes
results/report.md plus PNG figures in results/figures/.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from . import RESULTS_DIR  # noqa: E402

# Validated categorical palette (light mode), fixed order: one colour per configuration.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1f1f1e", "#6b6a63", "#e6e5e0"

METRICS = {
    "latency_mean_ms": "Mean latency (ms)",
    "latency_p95_ms": "p95 latency (ms)",
    "fps": "Throughput (FPS)",
    "energy_total_J_per_frame": "Energy per frame (J)",
}


def ci95(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return math.nan
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))


def summarize(perf: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (dataset, tag), g in perf.groupby(["dataset", "tag"], sort=False):
        row = {"dataset": dataset, "tag": tag, "runs": len(g)}
        for m in METRICS:
            v = g[m].astype(float).to_numpy()
            row[f"{m}_mean"] = np.nanmean(v) if not np.all(np.isnan(v)) else math.nan
            row[f"{m}_std"] = np.nanstd(v, ddof=1) if np.sum(~np.isnan(v)) > 1 else math.nan
            row[f"{m}_ci95"] = ci95(v)
        out.append(row)
    return pd.DataFrame(out)


def paired_tests(base: pd.DataFrame, other: pd.DataFrame, metric: str) -> dict:
    """Runs are paired by index (run 1 with run 1, ...)."""
    a = base.sort_values("run")[metric].astype(float).to_numpy()
    b = other.sort_values("run")[metric].astype(float).to_numpy()
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    res = {"n_pairs": len(a), "t_p": math.nan, "wilcoxon_p": math.nan}
    if len(a) >= 2 and np.any(a != b):
        res["t_p"] = float(stats.ttest_rel(a, b).pvalue)
    if len(a) >= 6 and np.any(a != b):
        res["wilcoxon_p"] = float(stats.wilcoxon(a, b).pvalue)
    return res


def compare(perf: pd.DataFrame, summary: pd.DataFrame, baseline: str) -> pd.DataFrame:
    rows = []
    for dataset, s in summary.groupby("dataset"):
        if baseline not in set(s.tag):
            continue
        b = s[s.tag == baseline].iloc[0]
        base_runs = perf[(perf.dataset == dataset) & (perf.tag == baseline)]
        for _, o in s.iterrows():
            if o.tag == baseline:
                continue
            runs = perf[(perf.dataset == dataset) & (perf.tag == o.tag)]
            lat = paired_tests(base_runs, runs, "latency_mean_ms")
            en = paired_tests(base_runs, runs, "energy_total_J_per_frame")
            eb, eo = b["energy_total_J_per_frame_mean"], o["energy_total_J_per_frame_mean"]
            rows.append(
                {
                    "dataset": dataset,
                    "tag": o.tag,
                    "speedup": b["latency_mean_ms_mean"] / o["latency_mean_ms_mean"],
                    "energy_reduction_pct": (eb - eo) / eb * 100 if eb and not math.isnan(eb) else math.nan,
                    "latency_t_p": lat["t_p"],
                    "latency_wilcoxon_p": lat["wilcoxon_p"],
                    "energy_t_p": en["t_p"],
                    "energy_wilcoxon_p": en["wilcoxon_p"],
                    "n_pairs": lat["n_pairs"],
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- plots
def _style(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=10)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(GRID)


def _colors(tags, order):
    return [PALETTE[order.index(t) % len(PALETTE)] for t in tags]


def bar_plot(summary, metric, path, order):
    datasets = list(dict.fromkeys(summary.dataset))
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4), squeeze=False, facecolor=SURFACE)
    for ax, ds in zip(axes[0], datasets):
        s = summary[summary.dataset == ds]
        mean, err = s[f"{metric}_mean"].to_numpy(), s[f"{metric}_ci95"].to_numpy()
        x = np.arange(len(s))
        ax.bar(x, mean, width=0.6, color=_colors(s.tag, order), edgecolor=SURFACE, linewidth=2)
        ax.errorbar(x, mean, yerr=np.nan_to_num(err), fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        for xi, m, e in zip(x, mean, np.nan_to_num(err)):
            if not math.isnan(m):
                ax.annotate(f"{m:.3g}", (xi, m + e), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8, color=INK)
        ax.set_xticks(x, s.tag, rotation=20, ha="right", fontsize=8)
        _style(ax, ds, METRICS[metric])
    fig.suptitle(f"{METRICS[metric]} — mean ± 95 % CI", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def speedup_plot(cmp, path, order, baseline):
    if cmp.empty:
        return
    datasets = list(dict.fromkeys(cmp.dataset))
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4), squeeze=False, facecolor=SURFACE)
    for ax, ds in zip(axes[0], datasets):
        c = cmp[cmp.dataset == ds]
        x = np.arange(len(c))
        ax.bar(x, c.speedup, width=0.6, color=_colors(c.tag, order), edgecolor=SURFACE, linewidth=2)
        ax.axhline(1, color=MUTED, linewidth=1, linestyle="--")
        for xi, v in zip(x, c.speedup):
            ax.annotate(f"{v:.2f}×", (xi, v), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8, color=INK)
        ax.set_xticks(x, c.tag, rotation=20, ha="right", fontsize=8)
        _style(ax, ds, f"Speed-up vs {baseline}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def boxplot(perf_dir: Path, summary, path, order):
    datasets = list(dict.fromkeys(summary.dataset))
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4), squeeze=False, facecolor=SURFACE)
    for ax, ds in zip(axes[0], datasets):
        tags = list(summary[summary.dataset == ds].tag)
        data = []
        for t in tags:
            files = sorted((perf_dir / t / ds).glob("run_*.csv"))
            data.append(pd.concat([pd.read_csv(f).wall_ms for f in files]).to_numpy() if files else np.array([]))
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.5, medianprops={"color": INK})
        for patch, col in zip(bp["boxes"], _colors(tags, order)):
            patch.set_facecolor(col)
            patch.set_edgecolor(col)
        for k in ("whiskers", "caps"):
            for line in bp[k]:
                line.set_color(MUTED)
        ax.set_xticks(range(1, len(tags) + 1), tags, rotation=20, ha="right", fontsize=8)
        _style(ax, ds, "Latency per frame (ms)")
    fig.suptitle("Latency distribution (all frames, all runs)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def pareto_plot(summary, acc, perf_dataset, acc_dataset, path, order):
    s = summary[summary.dataset == perf_dataset]
    a = acc[acc.dataset == acc_dataset].groupby("tag").last()
    s = s[s.tag.isin(a.index)]
    if s.empty:
        return False
    use_energy = not s["energy_total_J_per_frame_mean"].isna().all()
    xcol = "energy_total_J_per_frame_mean" if use_energy else "latency_mean_ms_mean"
    xlabel = "Energy per frame (J)" if use_energy else "Mean latency (ms) — energy unavailable"
    x = s[xcol].to_numpy()
    y = a.loc[s.tag, "mAP50_95"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.5, 4.5), facecolor=SURFACE)
    ax.scatter(x, y, s=70, c=_colors(s.tag, order), edgecolors=SURFACE, linewidths=2, zorder=3)
    # Pareto front: lowest cost for a given accuracy
    idx = np.argsort(x)
    front, best = [], -1
    for i in idx:
        if y[i] > best:
            front.append(i)
            best = y[i]
    ax.plot(x[front], y[front], color=MUTED, linewidth=1.5, linestyle="--", zorder=2, label="Pareto front")
    for xi, yi, t in zip(x, y, s.tag):
        ax.annotate(t, (xi, yi), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK)
    _style(ax, f"Accuracy vs cost — mAP on {acc_dataset}, cost on {perf_dataset}", "mAP@0.5:0.95")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.margins(x=0.35, y=0.15)  # room for the direct labels
    ax.legend(frameon=False, fontsize=8, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- streaming
STREAM_METRICS = ["throughput_fps", "latency_mean_ms", "latency_p95_ms", "drop_rate", "energy_total_J_per_frame"]


def _target(v) -> str:
    return "max" if float(v) <= 0 else f"{float(v):g} fps"


def stream_summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (dataset, tag, pipe, fps), g in df.groupby(["dataset", "tag", "pipeline", "target_fps"], sort=False):
        row = {"dataset": dataset, "tag": tag, "pipeline": pipe, "target_fps": fps, "runs": len(g)}
        for m in STREAM_METRICS:
            v = g[m].astype(float).to_numpy()
            ok = ~np.isnan(v)
            row[f"{m}_mean"] = float(v[ok].mean()) if ok.any() else math.nan
            row[f"{m}_std"] = float(v[ok].std(ddof=1)) if ok.sum() > 1 else math.nan
        out.append(row)
    return pd.DataFrame(out)


def stream_compare(df: pd.DataFrame, summ: pd.DataFrame) -> pd.DataFrame:
    """Each pipeline vs 'sequential' for the same model, dataset and arrival rate."""
    rows = []
    for _, o in summ[summ.pipeline != "sequential"].iterrows():
        key = (summ.dataset == o.dataset) & (summ.tag == o.tag) & (summ.target_fps == o.target_fps)
        base = summ[key & (summ.pipeline == "sequential")]
        if base.empty:
            continue
        b = base.iloc[0]
        sel = lambda pipe: df[(df.dataset == o.dataset) & (df.tag == o.tag) & (df.target_fps == o.target_fps) & (df.pipeline == pipe)]
        thr = paired_tests(sel("sequential"), sel(o.pipeline), "throughput_fps")
        lat = paired_tests(sel("sequential"), sel(o.pipeline), "latency_mean_ms")
        rows.append(
            {
                "dataset": o.dataset,
                "tag": o.tag,
                "pipeline": o.pipeline,
                "target_fps": o.target_fps,
                "throughput_gain": o.throughput_fps_mean / b.throughput_fps_mean,
                "latency_ratio": o.latency_mean_ms_mean / b.latency_mean_ms_mean,
                "throughput_t_p": thr["t_p"],
                "latency_t_p": lat["t_p"],
                "n_pairs": thr["n_pairs"],
            }
        )
    return pd.DataFrame(rows)


def stream_plot(summ: pd.DataFrame, path: Path):
    """Latency p95 vs throughput, one panel per (dataset, model); each pipeline is a line
    going from the slowest arrival rate to saturation."""
    panels = list(dict.fromkeys(zip(summ.dataset, summ.tag)))
    pipes = list(dict.fromkeys(["sequential"] + list(summ.pipeline)))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.5), squeeze=False, facecolor=SURFACE, sharey=True)
    for ax, (ds, tag) in zip(axes[0], panels):
        s = summ[(summ.dataset == ds) & (summ.tag == tag)]
        for k, pipe in enumerate(pipes):
            g = s[s.pipeline == pipe].copy()
            if g.empty:
                continue
            g["order"] = g.target_fps.map(lambda f: math.inf if f <= 0 else f)
            g = g.sort_values("order")
            col = PALETTE[k % len(PALETTE)]
            ax.plot(g.throughput_fps_mean, g.latency_p95_ms_mean, color=col, linewidth=2, zorder=2)
            ax.scatter(g.throughput_fps_mean, g.latency_p95_ms_mean, s=60, color=col, edgecolors=SURFACE, linewidths=2, zorder=3, label=pipe)
            dy = 6 if k % 2 else -12  # one pipeline labelled above, the other below
            for _, r in g.iterrows():
                ax.annotate(_target(r.target_fps), (r.throughput_fps_mean, r.latency_p95_ms_mean),
                            xytext=(6, dy), textcoords="offset points", fontsize=8, color=MUTED)
        _style(ax, f"{tag} — {ds}", "End-to-end p95 latency (ms)")
        ax.set_xlabel("Processed throughput (FPS)", color=MUTED)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.margins(x=0.2, y=0.15)
        ax.legend(frameon=False, fontsize=8, labelcolor=MUTED, loc="upper left")
    fig.suptitle("Streaming — throughput vs p95 latency, from 30 fps to saturation (bottom right = better)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def stream_section(out_dir: Path, fig_dir: Path) -> list[str]:
    f = out_dir / "stream_summary.csv"
    if not f.exists():
        return []
    df = pd.read_csv(f)
    summ = stream_summarize(df)
    lines = [
        "## Streaming (frames arriving as from a camera; mean ± std over runs)",
        "",
        "Latency = from frame arrival to the output of its detections, waiting time included. "
        "\"max\" = frames sent as fast as the pipeline accepts them.",
        "",
        "| Configuration | Pipeline | Arrival | Dataset | Runs | Throughput (FPS) | Latency (ms) | p95 (ms) | Dropped frames | Energy/frame (mJ) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in summ.iterrows():
        e = r.energy_total_J_per_frame_mean * 1e3
        lines.append(
            f"| {r.tag} | {r.pipeline} | {_target(r.target_fps)} | {r.dataset} | {r.runs} | {_pm(r, 'throughput_fps', 1)} | "
            f"{_pm(r, 'latency_mean_ms', 1)} | {_pm(r, 'latency_p95_ms', 1)} | {r.drop_rate_mean * 100:.1f} % | {_fmt(e, 1)} |"
        )
    lines.append("")
    cmp = stream_compare(df, summ)
    if not cmp.empty:
        lines += [
            "### Pipelines compared with sequential mode (same model, same arrival rate)",
            "",
            "| Configuration | Pipeline | Arrival | Dataset | Throughput gain | Latency (ratio) | p (paired t, throughput) | p (paired t, latency) | Pairs |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for _, c in cmp.iterrows():
            lines.append(
                f"| {c.tag} | {c.pipeline} | {_target(c.target_fps)} | {c.dataset} | {c.throughput_gain:.2f}× | {c.latency_ratio:.2f}× | "
                f"{_fmt(c.throughput_t_p, 4)} | {_fmt(c.latency_t_p, 4)} | {c.n_pairs} |"
            )
        lines.append("")
        cmp.to_csv(out_dir / "stream_comparison.csv", index=False)
    stream_plot(summ, fig_dir / "stream_tradeoff.png")
    summ.to_csv(out_dir / "stream_aggregate.csv", index=False)
    return lines + ["![Streaming: throughput vs latency](figures/stream_tradeoff.png)", ""]


# --------------------------------------------------------------------------- pose (F2G-Pose)
POSE_METRICS = ("latency_mean_ms", "latency_p95_ms", "pre_mean_ms", "model_mean_ms", "fps", "energy_total_J_per_frame")


def pose_section(out_dir: Path) -> list[str]:
    acc_file, perf_file = out_dir / "pose_accuracy_summary.csv", out_dir / "pose_perf_summary.csv"
    lines = []
    if acc_file.exists():
        acc = pd.read_csv(acc_file)
        lines += [
            "## 6D pose (F2G-Pose): accuracy",
            "",
            "AUC = area under the 3D IoU curve (%); VUS = pose accuracy surface at 5°/10° × 2/5 cm (%). "
            "Rows not marked full test use a subset or the bundled single-object sample.",
            "",
            "| Configuration | Split | Full test | Objects | AUC25 | AUC50 | AUC75 | VUS 5°2cm | VUS 10°5cm | Rotation (°) | Translation (cm) |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for _, r in acc.groupby(["tag", "split", "protocol"], sort=False).last().reset_index().iterrows():
            lines.append(
                f"| {r.tag} | {r.split} | {'yes' if str(r.is_full_test) == 'True' else 'no'} | {r.samples} | {_fmt(r.AUC25)} | {_fmt(r.AUC50)} | "
                f"{_fmt(r.AUC75)} | {_fmt(r.VUS_5deg_2cm)} | {_fmt(r.VUS_10deg_5cm)} | {_fmt(r.rotation_err_deg)} | {_fmt(r.translation_err_cm, 3)} |"
            )
        lines.append("")
    if perf_file.exists():
        perf = pd.read_csv(perf_file)
        lines += [
            "## 6D pose (F2G-Pose): latency, throughput, energy (mean ± std over runs)",
            "",
            "Latency = RGB-D in, pose out (pre-processing + upload + network + decoding); model = network only.",
            "",
            "| Configuration | Split | Mode | Runs | Latency (ms) | p95 (ms) | Pre (ms) | Model (ms) | FPS | Energy/frame (mJ) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for (tag, split, mode), g in perf.groupby(["tag", "split", "mode"], sort=False):
            r = {"tag": tag}
            for m in POSE_METRICS:
                v = g[m].astype(float)
                r[f"{m}_mean"], r[f"{m}_std"] = v.mean(), v.std(ddof=1) if len(v) > 1 else math.nan
            e = f"{_fmt(r['energy_total_J_per_frame_mean'] * 1e3, 1)}"
            lines.append(
                f"| {tag} | {split} | {mode} | {len(g)} | {_pm(r, 'latency_mean_ms')} | {_pm(r, 'latency_p95_ms')} | "
                f"{_pm(r, 'pre_mean_ms')} | {_pm(r, 'model_mean_ms')} | {_pm(r, 'fps', 1)} | {e} |"
            )
        lines.append("")
        stage_cols = [c for c in ("radio_mean_ms", "fusion_mean_ms", "dgcnn_mean_ms", "transformer_mean_ms", "heads_mean_ms") if c in perf]
        if stage_cols and perf[stage_cols].notna().any().any():
            lines += [
                "### F2G-Pose: time per network stage (ms, mean over runs; CUDA events)",
                "",
                "| Configuration | Mode | Pre-processing | RADIO | Fusion | DGCNN | MoE transformer | Heads + rest | Network |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
            for (tag, mode), g in perf.groupby(["tag", "mode"], sort=False):
                v = {c: g[c].astype(float).mean() for c in stage_cols + ["pre_mean_ms", "model_mean_ms"] if c in g}
                lines.append(
                    f"| {tag} | {mode} | {_fmt(v.get('pre_mean_ms'))} | {_fmt(v.get('radio_mean_ms'))} | {_fmt(v.get('fusion_mean_ms'))} | "
                    f"{_fmt(v.get('dgcnn_mean_ms'))} | {_fmt(v.get('transformer_mean_ms'))} | {_fmt(v.get('heads_mean_ms'))} | {_fmt(v.get('model_mean_ms'))} |"
                )
            lines.append("")
    return lines


# --------------------------------------------------------------------------- markdown
def _fmt(v, nd=2):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:.{nd}f}"


def _pm(row, m, nd=2):
    mean, std = row[f"{m}_mean"], row[f"{m}_std"]
    return f"{_fmt(mean, nd)} ± {_fmt(std, nd)}" if not math.isnan(std) else _fmt(mean, nd)


def build(baseline: str | None = None, acc_dataset: str = "coco", out_dir: Path = RESULTS_DIR) -> Path:
    perf_file, acc_file = out_dir / "perf_summary.csv", out_dir / "accuracy_summary.csv"
    perf = pd.read_csv(perf_file) if perf_file.exists() else pd.DataFrame()
    acc = pd.read_csv(acc_file) if acc_file.exists() else pd.DataFrame()
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# Evaluation report", ""]

    if not acc.empty:
        lines += ["## Accuracy", "", "| Configuration | Dataset | Images | mAP@0.5:0.95 | mAP@0.5 | mAP small objects |", "|---|---|---|---|---|---|"]
        for _, r in acc.groupby(["tag", "dataset"], sort=False).last().reset_index().iterrows():
            lines.append(f"| {r.tag} | {r.dataset} | {r.n_images} | {_fmt(r.mAP50_95, 3)} | {_fmt(r.mAP50, 3)} | {_fmt(r.mAP_small, 3)} |")
        lines.append("")

    if not perf.empty:
        order = list(dict.fromkeys(([baseline] if baseline else []) + list(perf.tag)))
        summary = summarize(perf)
        lines += [
            "## Latency, throughput, energy (mean ± std over runs)",
            "",
            "| Configuration | Dataset | Runs | Latency (ms) | p95 (ms) | FPS | Energy/frame (mJ) |",
            "|---|---|---|---|---|---|---|",
        ]
        for _, r in summary.iterrows():
            e_mean = r["energy_total_J_per_frame_mean"] * 1e3
            e_std = r["energy_total_J_per_frame_std"] * 1e3
            e = f"{_fmt(e_mean, 1)} ± {_fmt(e_std, 1)}" if not math.isnan(e_std) else _fmt(e_mean, 1)
            lines.append(
                f"| {r.tag} | {r.dataset} | {r.runs} | {_pm(r, 'latency_mean_ms')} | {_pm(r, 'latency_p95_ms')} | {_pm(r, 'fps', 1)} | {e} |"
            )
        lines.append("")

        for m in ("latency_mean_ms", "fps", "energy_total_J_per_frame"):
            if not summary[f"{m}_mean"].isna().all():
                bar_plot(summary, m, fig_dir / f"{m}.png", order)
                lines.append(f"![{METRICS[m]}](figures/{m}.png)")
        boxplot(out_dir / "perf", summary, fig_dir / "latency_boxplot.png", order)
        lines += ["![Latency distribution](figures/latency_boxplot.png)", ""]

        if baseline:
            cmp = compare(perf, summary, baseline)
            if not cmp.empty:
                lines += [
                    f"## Comparison with baseline `{baseline}`",
                    "",
                    "| Configuration | Dataset | Speed-up | Energy reduction | p (paired t, latency) | p (Wilcoxon, latency) | Pairs |",
                    "|---|---|---|---|---|---|---|",
                ]
                for _, c in cmp.iterrows():
                    red = f"{c.energy_reduction_pct:.1f} %" if not math.isnan(c.energy_reduction_pct) else "—"
                    lines.append(
                        f"| {c.tag} | {c.dataset} | {c.speedup:.2f}× | {red} | {_fmt(c.latency_t_p, 4)} | {_fmt(c.latency_wilcoxon_p, 4)} | {c.n_pairs} |"
                    )
                lines.append("")
                speedup_plot(cmp, fig_dir / "speedup.png", order, baseline)
                lines += ["![Speed-up](figures/speedup.png)", ""]
                cmp.to_csv(out_dir / "comparison.csv", index=False)

        if not acc.empty:
            for ds in dict.fromkeys(summary.dataset):
                p = fig_dir / f"pareto_{ds}.png"
                if pareto_plot(summary, acc, ds, acc_dataset, p, order):
                    lines += [f"![Pareto {ds}](figures/{p.name})"]
            lines.append("")
        summary.to_csv(out_dir / "perf_aggregate.csv", index=False)

    lines += stream_section(out_dir, fig_dir)
    lines += pose_section(out_dir)
    lines += ["", "_Wilcoxon: requires at least 6 paired runs. Energy \"—\": no counter available (e.g. macOS)._"]
    path = out_dir / "report.md"
    path.write_text("\n".join(lines))
    return path
