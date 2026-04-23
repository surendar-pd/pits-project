from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def save_bar_plot(
    *,
    frame: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    ylabel: str,
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 5))
    sns.barplot(data=frame, x=x, y=y, hue=x, legend=False, palette="deep")
    plt.title(title)
    plt.xlabel("")
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_error_bar_plot(
    *,
    frame: pd.DataFrame,
    x: str,
    y: str,
    yerr: str,
    title: str,
    ylabel: str,
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_frame = frame.copy()
    plt.figure(figsize=(9, 5))
    sns.barplot(data=plot_frame, x=x, y=y, hue=x, legend=False, palette="deep")
    plt.errorbar(
        x=range(len(plot_frame)),
        y=plot_frame[y],
        yerr=plot_frame[yerr],
        fmt="none",
        ecolor="black",
        elinewidth=1.25,
        capsize=4,
    )
    plt.title(title)
    plt.xlabel("")
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_line_plot(
    *,
    frame: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    ylabel: str,
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))
    sns.lineplot(data=frame, x=x, y=y)
    plt.title(title)
    plt.xlabel(x.replace("_", " ").title())
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_line_plot_with_band(
    *,
    frame: pd.DataFrame,
    x: str,
    y: str,
    yerr: str,
    series: str,
    title: str,
    ylabel: str,
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))
    for label, group in frame.groupby(series, sort=False):
        ordered = group.sort_values(x)
        plt.plot(ordered[x], ordered[y], label=label, linewidth=2)
        lower = ordered[y] - ordered[yerr]
        upper = ordered[y] + ordered[yerr]
        plt.fill_between(ordered[x], lower, upper, alpha=0.18)

    plt.title(title)
    plt.xlabel(x.replace("_", " ").title())
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
