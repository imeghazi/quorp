"""Generic plotting utilities for comparing exact vs estimated metrics.

Convention: series names are formatted as "<base>_exact" or "<base>_estimated".
Series sharing the same <base> get the same hue; the "estimated" variant is
rendered as a lighter/desaturated version with a distinct linestyle/hatch,
so exact and estimated curves for the same quantity are visually paired.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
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
