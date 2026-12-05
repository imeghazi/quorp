"""Generic plotting utilities for comparing exact vs estimated metrics.

Convention: series names are formatted as "<base>_exact" or "<base>_estimated".
Series sharing the same <base> get the same hue; the "estimated" variant is
rendered as a lighter/desaturated version with a distinct linestyle/hatch,
so exact and estimated curves for the same quantity are visually paired.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from typing import TYPE_CHECKING

import polars as pl

from quantum_or_problems._optional import require
from quantum_or_problems.analysis.utils import aggregate_over

if TYPE_CHECKING:
    import matplotlib.pyplot as plt


def _plt():
    """matplotlib.pyplot, loaded on first use (extra: analysis)."""
    return require("matplotlib.pyplot", "analysis", feature="Plotting")

VARIANT_SUFFIXES = ("exact", "estimated")

VARIANT_STYLE = {
    "exact": {"linestyle": "-", "alpha": 1.0, "hatch": None, "marker": "o"},
    "estimated": {"linestyle": "--", "alpha": 0.55, "hatch": "//", "marker": "s"},
}


def split_series_name(name: str) -> tuple[str, str]:
    """Split 'encoding_exact' -> ('encoding', 'exact'). Falls back to
    ('name', 'exact') if no known variant suffix is found."""
    for variant in VARIANT_SUFFIXES:
        suffix = f"_{variant}"
        if name.endswith(suffix):
            return name[: -len(suffix)], variant
    return name, "exact"


def to_global_plot_df(df):
    long = pl.concat(
        [
            df.select(
                "n_cities",
                (pl.col("encoding") + "_exact").alias("series"),
                pl.col("total_influence_exact").alias("value"),
            ),
            df.select(
                "n_cities",
                (pl.col("encoding") + "_estimated").alias("series"),
                pl.col("total_influence_estimated").alias("value"),
            ),
        ],
        how="vertical_relaxed",
    ).drop_nulls("value")
    return aggregate_over(
        long, key_columns=("n_cities", "series"), value_columns=("value",)
    )


def to_local_plot_df(df):
    long = pl.concat(
        [
            df.select(
                "n_cities",
                (pl.col("encoding") + "_exact").alias("series"),
                pl.col("local_influence_exact").alias("value"),
            ),
            df.select(
                "n_cities",
                (pl.col("encoding") + "_estimated").alias("series"),
                pl.col("local_influence_estimated").alias("value"),
            ),
        ],
        how="vertical_relaxed",
    ).drop_nulls("value")
    agg_df = aggregate_over(
        long, key_columns=("n_cities", "series"), value_columns=("value",)
    )
    return (
        agg_df.with_columns(
            pl.int_ranges(pl.col("value").list.len()).alias("qubit_index")
        )
        .explode("value", "qubit_index")
        .sort("n_cities", "series", "qubit_index")
    )


def to_spectral_plot_df(df):
    long = df.select(
        "n_cities",
        (pl.col("encoding") + "_exact").alias("series"),
        pl.col("spectral_weights").alias("value"),
    ).drop_nulls("value")

    if long.is_empty():
        raise ValueError("Nothing to plot")
    agg_df = aggregate_over(
        long, key_columns=("n_cities", "series"), value_columns=("value",)
    )
    return (
        agg_df.with_columns(pl.int_ranges(pl.col("value").list.len()).alias("degree"))
        .explode("value", "degree")
        .sort("n_cities", "series", "degree")
    )


@dataclass
class ColorRegistry:
    """Assigns a stable base color to each metric base name, in order of
    first appearance, from a matplotlib colormap."""

    cmap_name: str = "tab10"
    _base_colors: dict[str, tuple] = field(default_factory=dict)

    def color_for(self, series_name: str) -> tuple:
        base, _ = split_series_name(series_name)
        if base not in self._base_colors:
            cmap = _plt().get_cmap(self.cmap_name)
            idx = len(self._base_colors) % cmap.N
            self._base_colors[base] = cmap(idx)
        return self._base_colors[base]

    def style_for(self, series_name: str) -> dict:
        base, variant = split_series_name(series_name)
        color = self.color_for(series_name)
        style = dict(VARIANT_STYLE.get(variant, VARIANT_STYLE["exact"]))
        style["color"] = color
        style["label"] = f"{base} ({variant})" if variant != "exact" else base
        return style


def plot_lines(
    df: pl.DataFrame,
    x_col: str,
    series_col: str,
    value_col: str,
    *,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    ax: plt.Axes | None = None,
    registry: ColorRegistry | None = None,
    save_path: str | None = None,
):
    """Generic line plot: one line per distinct value of `series_col`,
    x-axis from `x_col`, y-axis from `value_col`."""
    registry = registry or ColorRegistry()
    own_fig = ax is None
    if own_fig:
        fig, ax = _plt().subplots(figsize=(8, 5))

    pivot_df = df.pivot(on=series_col, index=x_col, values=value_col).sort(x_col)
    x = pivot_df[x_col].to_numpy()
    series_names = [c for c in pivot_df.columns if c != x_col]

    for name in series_names:
        style = registry.style_for(name)
        y = pivot_df[name].to_numpy()
        ax.plot(
            x,
            y,
            marker=style["marker"],
            linestyle=style["linestyle"],
            alpha=style["alpha"],
            color=style["color"],
            label=style["label"],
        )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(title=series_col)

    if own_fig:
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
        return fig, ax
    return ax


def plot_grouped_bar(
    df: pl.DataFrame,
    index_col: str,
    series_col: str,
    value_col: str,
    *,
    filter_col: str | None = None,
    filter_value=None,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    ylim: tuple[float, float] | None = None,
    ax: plt.Axes | None = None,
    registry: ColorRegistry | None = None,
    save_path: str | None = None,
):
    """Generic grouped bar chart, one group of bars per index value, one bar
    per distinct value of `series_col`."""
    registry = registry or ColorRegistry()
    own_fig = ax is None
    if own_fig:
        fig, ax = _plt().subplots(figsize=(10, 5))

    if filter_col is not None:
        df = df.filter(pl.col(filter_col) == filter_value)

    pivot_df = (
        df.pivot(on=series_col, index=index_col, values=value_col)
        .sort(index_col)
        .fill_null(0.0)
    )
    x = pivot_df[index_col].to_numpy()
    series_names = [c for c in pivot_df.columns if c != index_col]
    width = 0.8 / max(len(series_names), 1)

    for idx, name in enumerate(series_names):
        style = registry.style_for(name)
        offset = (idx - len(series_names) / 2 + 0.5) * width
        y = pivot_df[name].to_numpy()
        ax.bar(
            x + offset,
            y,
            width=width,
            label=style["label"],
            color=style["color"],
            alpha=style["alpha"],
            hatch=style["hatch"],
            edgecolor="black",
            linewidth=0.5,
        )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.set_xticks(x)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    ax.legend(title=series_col)

    if own_fig:
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
        return fig, ax
    return ax


def plot_bar(
    df: pl.DataFrame,
    index_col: str,
    value_col: str,
    *,
    filter_col: str | None = None,
    filter_value=None,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    ylim: tuple[float, float] | None = None,
    ax: plt.Axes | None = None,
    registry: ColorRegistry | None = None,
    save_path: str | None = None,
    missing_color: str = "lightgray",
    missing_hatch: str = "//",
    missing_height: float = 100.0,
):
    """Generic simple bar chart, one bar per index value.
    Bars with a None/null value are drawn with a special style."""
    registry = registry or ColorRegistry()
    own_fig = ax is None
    if own_fig:
        fig, ax = _plt().subplots(figsize=(10, 5))

    if filter_col is not None:
        df = df.filter(pl.col(filter_col) == filter_value)

    df = df.sort(index_col)
    x = df[index_col].to_numpy()
    y_raw = df[value_col].to_list()  # garde les None, pas de to_numpy() ici

    for xi, yi in zip(x, y_raw):
        if yi is None:
            ax.bar(
                xi,
                missing_height,
                color=missing_color,
                alpha=0.6,
                hatch=missing_hatch,
                edgecolor="black",
                linewidth=0.5,
            )
        else:
            style = registry.style_for(str(xi))
            ax.bar(
                xi,
                yi,
                color=style["color"],
                alpha=style["alpha"],
                hatch=style["hatch"],
                edgecolor="black",
                linewidth=0.5,
            )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.set_xticks(x)
    ax.set_xticklabels(x, rotation=45, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.6)

    if own_fig:
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
        return fig, ax
    return ax


def plot_vs_size(
    df: pl.DataFrame,
    metrics: list[tuple],
    *,
    x_col: str = "problem_size",
    series_col: str = "algorithm",
    xlabel: str = "Instance size",
    ncols: int = 3,
    registry: ColorRegistry | None = None,
    title: str = "",
    save_path: str | None = None,
):
    """
    Evolution of several metrics with the instance size: one panel per
    metric, x = size, one line per series (e.g. algorithm), with an error
    band when a std column is given.

    Args:
        df:      one row per (series, size), e.g. stats.summarize(...,
                 by=["algorithm", "problem_size"]).
        metrics: (value_col, std_col or None, ylabel[, option]) per panel,
                 option "log" (log scale) or "rate" (values in [0, 1]);
                 panels whose column is missing or all null are skipped.
                 Error bands are clipped at 0 (and at 1 for rates).
        registry: shared ColorRegistry so a series keeps its color everywhere.

    Returns:
        (fig, axes).
    """
    plt = _plt()
    import numpy as np

    registry = registry or ColorRegistry()
    metrics = [m for m in metrics if m[0] in df.columns and df[m[0]].drop_nulls().len() > 0]
    if not metrics:
        raise ValueError("None of the metrics is present in the table.")
    nrows = -(-len(metrics) // ncols)
    ncols = min(ncols, len(metrics))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4 * nrows), squeeze=False)
    for ax, metric in zip(axes.flat, metrics):
        col, std_col, ylabel = metric[:3]
        option = metric[3] if len(metric) > 3 else None
        log, rate = option == "log", option == "rate"
        for (name,), sub in df.sort(x_col).group_by(series_col, maintain_order=True):
            sub = sub.filter(pl.col(col).is_not_null())
            if sub.is_empty():
                continue
            color = registry.color_for(str(name))
            x, y = sub[x_col].to_numpy(), sub[col].to_numpy().astype(float)
            ax.plot(x, y, marker="o", color=color, label=str(name))
            if std_col and std_col in sub.columns:
                s = sub[std_col].fill_null(0).to_numpy().astype(float)
                low = np.maximum(y - s, 1e-12 if log else 0.0)
                high = np.minimum(y + s, 1.0) if rate else y + s
                ax.fill_between(x, low, high, color=color, alpha=0.15)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        sizes = sorted(df[x_col].drop_nulls().unique().to_list())
        if len(sizes) <= 15:  # one tick per size present
            ax.set_xticks(sizes)
        if rate:
            ax.set_ylim(-0.03, 1.03)
        if log:
            ax.set_yscale("log")
        ax.grid(True, linestyle="--", alpha=0.6)
    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, title=series_col, loc="upper center",
               ncol=min(len(labels), 5), bbox_to_anchor=(0.5, 1.0))
    if title:
        fig.suptitle(title, y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig, axes
