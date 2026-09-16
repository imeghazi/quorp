"""Generic plotting utilities for comparing exact vs estimated metrics.

Convention: series names are formatted as "<base>_exact" or "<base>_estimated".
Series sharing the same <base> get the same hue; the "estimated" variant is
rendered as a lighter/desaturated version with a distinct linestyle/hatch,
so exact and estimated curves for the same quantity are visually paired.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import polars as pl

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


# ---------------------------------------------------------------------------
# Explode helper — nested storage (one row per instance/encoding, list
# columns for per-qubit / per-degree values) -> long format (one row per
# index position) expected by plot_lines / plot_grouped_bar below.
#
# Storage stays nested (compact, joinable 1:1 on instance_id, matches the
# `histories` list-column convention used elsewhere in this codebase);
# only the plotting layer flattens it, and only right before drawing.
# ---------------------------------------------------------------------------


def explode_indexed(
    df: pl.DataFrame,
    list_cols: dict[str, str],
    *,
    index_name: str = "index",
    series_col: str = "encoding",
    id_cols: tuple[str, ...] = ("instance_id", "n_cities"),
) -> pl.DataFrame:
    """
    Unpacks one or more parallel list columns (same length per row, e.g.
    "local_influence_exact" and "local_influence_estimated", or a single
    "spectral_weights") into long format: one row per (id_cols, series,
    index_name), with a `series` column built as "<encoding>_<variant>"
    matching split_series_name's convention, and a single `value` column.

    Args:
        df:          nested DataFrame, one row per (instance, encoding),
                    as produced by compute_instance_influence.
        list_cols:   mapping of {variant_name: list_column_name}, e.g.
                    {"exact": "local_influence_exact",
                     "estimated": "local_influence_estimated"}.
                    Use a single entry (e.g. {"exact": "spectral_weights"})
                    for columns with no estimated counterpart.
        index_name:  name of the exploded position column, e.g.
                    "qubit_index" or "degree".
        series_col:  column in `df` holding the base series name (e.g.
                    "encoding"); combined with each variant to build the
                    output `series` column ("<encoding>_<variant>").
        id_cols:     columns to carry through untouched (must be constant
                    within each exploded row group).

    Returns:
        Long-format DataFrame with columns: *id_cols, "series", index_name,
        "value" — ready for plot_lines(x_col=index_name, series_col="series",
        value_col="value") or plot_grouped_bar with the same args.
    """
    parts = []
    for variant, list_col in list_cols.items():
        parts.append(
            df.select([*id_cols, series_col, list_col])
            .with_columns((pl.col(series_col) + f"_{variant}").alias("series"))
            .with_columns(pl.int_ranges(pl.col(list_col).list.len()).alias(index_name))
            .explode([list_col, index_name])
            .rename({list_col: "value"})
            .drop(series_col)
        )

    return pl.concat(parts, how="vertical_relaxed")


def aggregate_over_instances(
    df: pl.DataFrame,
    *,
    group_cols: tuple[str, ...],
    value_col: str = "value",
    agg: str = "mean",
) -> pl.DataFrame:
    """
    Collapses multiple instances into one row per group, so plot_lines /
    plot_grouped_bar's pivot(index=x_col, columns=series_col) has a single
    value per (x, series) cell instead of one per instance.

    Without this, pivoting long-format data with several instances sharing
    the same (x_col, series) pair — e.g. several seeds at the same
    n_cities/qubit_index — hits duplicate index/column combinations;
    polars' pivot then drops those cells rather than raising, so the plot
    silently ends up empty ("No artists with labels found").

    Args:
        df:         long-format DataFrame (e.g. explode_indexed's output),
                   still containing one row per instance.
        group_cols: columns identifying a plot cell, e.g.
                   ("n_cities", "series") for a global-influence line plot,
                   or ("qubit_index", "series") for a single instance's
                   local-influence bar chart, or ("n_cities", "qubit_index",
                   "series") to average local influence across instances
                   at each size. Do NOT include "instance_id" — that's
                   exactly the column being collapsed.
        value_col:  column to aggregate.
        agg:        "mean", "median", "sum", "min", or "max".

    Returns:
        DataFrame with columns *group_cols, value_col (aggregated), and
        "n_instances" (count contributing to each cell, for sanity-checking
        sparse groups).
    """
    aggs = {
        "mean": pl.col(value_col).mean(),
        "median": pl.col(value_col).median(),
        "sum": pl.col(value_col).sum(),
        "min": pl.col(value_col).min(),
        "max": pl.col(value_col).max(),
    }
    if agg not in aggs:
        raise ValueError(f"Unsupported agg {agg!r}; choose from {list(aggs)}.")

    return (
        df.group_by(list(group_cols))
        .agg(aggs[agg].alias(value_col), pl.len().alias("n_instances"))
        .sort(list(group_cols))
    )


def to_global_plot_df(df: pl.DataFrame) -> pl.DataFrame:
    """
    influence_df (one row per instance/encoding) -> one row per
    (n_cities, series), averaged over instances. Ready for
    plot_lines(x_col="n_cities", series_col="series", value_col="value").
    """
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
        ]
    )
    return (
        long.group_by("n_cities", "series")
        .agg(pl.col("value").mean())
        .sort("n_cities", "series")
    )


def to_local_plot_df(df: pl.DataFrame) -> pl.DataFrame:
    """
    influence_df -> one row per (n_cities, series, qubit_index), averaged
    over instances. Ready for plot_lines / plot_grouped_bar with
    x_col/index_col="qubit_index", series_col="series", value_col="value"
    (filter to one n_cities first if several sizes are present).
    """
    long = pl.concat(
        [
            df.select(
                "n_cities",
                (pl.col("encoding") + "_exact").alias("series"),
                pl.col("local_influence_exact").alias("values"),
            ),
            df.select(
                "n_cities",
                (pl.col("encoding") + "_estimated").alias("series"),
                pl.col("local_influence_estimated").alias("values"),
            ),
        ]
    ).with_columns(pl.int_ranges(pl.col("values").list.len()).alias("qubit_index"))
    long = long.explode(["values", "qubit_index"]).rename({"values": "value"})
    return (
        long.group_by("n_cities", "series", "qubit_index")
        .agg(pl.col("value").mean())
        .sort("n_cities", "series", "qubit_index")
    )


def to_spectral_plot_df(df: pl.DataFrame) -> pl.DataFrame:
    """
    influence_df -> one row per (n_cities, series, degree), averaged over
    instances. No estimated variant (spectral weights are exact-only).
    Ready for plot_grouped_bar(index_col="degree", series_col="series",
    value_col="value", filter_col="n_cities", filter_value=...).
    """
    long = df.select(
        "n_cities",
        (pl.col("encoding") + "_exact").alias("series"),
        pl.col("spectral_weights").alias("values"),
    ).with_columns(pl.int_ranges(pl.col("values").list.len()).alias("degree"))
    long = long.explode(["values", "degree"]).rename({"values": "value"})
    return (
        long.group_by("n_cities", "series", "degree")
        .agg(pl.col("value").mean())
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
            cmap = plt.get_cmap(self.cmap_name)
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
        fig, ax = plt.subplots(figsize=(8, 5))

    pivot_df = df.pivot(index=x_col, columns=series_col, values=value_col).sort(x_col)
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
        fig, ax = plt.subplots(figsize=(10, 5))

    if filter_col is not None:
        df = df.filter(pl.col(filter_col) == filter_value)

    pivot_df = (
        df.pivot(index=index_col, columns=series_col, values=value_col)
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
