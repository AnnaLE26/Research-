# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Frequency Tables Custom Surveys
# A simple file to display frequency tables for custom surveys.

# %%
# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS - All necessary libraries for THE COMPLETE TOOLKIT - including
# functions from other files. Useful incase you copy other functions into this
# file or use the funcions here in another toolkit file. Feel free to exclude
# what isn't needed if you don't use everything from the toolkit
# ─────────────────────────────────────────────────────────────────────────────
import re
import warnings
from pathlib import Path
from typing import Optional, Union
import ftfy
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from scipy import stats
from scipy.stats import chi2_contingency, f_oneway, mannwhitneyu
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

console = Console()
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

# %%
# ─────────────────────────────────────────────────────────────────────────────
# Import data from saved files (see LoadData notebook for more information)
# ─────────────────────────────────────────────────────────────────────────────

import pickle

WORKSPACE = Path(r"C:/Users/RobertBracht/python_test02") # Windows\
#WORKSPACE = Path("/Users/you/your-project-folder")     # Mac/Linux

with open(WORKSPACE / "survey_data.pkl", "rb") as f:
    data = pickle.load(f)

df           = data["df"]
questions    = data["questions"]
demographics = data["demographics"]


# %% [markdown]
# First please load this helper function in order to display useful charts in addition to the frequency table itself.

# %%
def _bar_chart(labels, values, title: str, xlabel: str = "%"):
    """Horizontal bar chart for a single question."""
    fig, ax = plt.subplots(figsize=(9, max(3, len(labels) * 0.45)))
    colors = plt.cm.Blues_r(np.linspace(0.2, 0.75, len(labels)))
    bars = ax.barh(range(len(labels)), values, color=colors, edgecolor="white", height=0.65)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([str(l)[:55] for l in labels], fontsize=9)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=8.5)
    plt.tight_layout()
    plt.show()


# %%
# ─────────────────────────────────────────────────────────────────────────────
# Frequency table for single-select items
# ─────────────────────────────────────────────────────────────────────────────

def frequency_table(
    df: pd.DataFrame,
    question_code: str,
    questions: dict,
    sort_by: str = "scale",          # "scale" | "count" | "alpha"
    exclude_values: Optional[list] = None,
    show_chart: bool = False,
    return_df: bool = False,
) -> Optional[pd.DataFrame]:
    """
    Print a formatted frequency table for a single-choice question.

    Parameters
    ----------
    sort_by        : "scale"  = use the order defined in questions[code]["scale"]
                    "count"  = descending by n
                    "alpha"  = alphabetical
    exclude_values : list of answer strings to drop (e.g. ["Don't know", "No answer"])
    show_chart     : plot a horizontal bar chart
    return_df      : return the result as a DataFrame
    """
    meta = questions.get(question_code, {})
    col = meta.get("col")
    if not col or col not in df.columns:
        console.print(f"[red]Column for {question_code} not found.[/red]")
        return None

    label = meta.get("label", question_code)
    scale = meta.get("scale", [])

    series = df[col].dropna()
    if exclude_values:
        series = series[~series.isin(exclude_values)]

    counts = series.value_counts()
    total = counts.sum()

    # Sort
    if sort_by == "scale" and scale:
        ordered = [s for s in scale if s in counts.index]
        others = [s for s in counts.index if s not in ordered]
        index_order = ordered + others
        counts = counts.reindex(index_order).dropna()
    elif sort_by == "count":
        counts = counts.sort_values(ascending=False)
    else:
        counts = counts.sort_index()

    result = pd.DataFrame({
        "Answer": counts.index,
        "n": counts.values,
        "%": (counts.values / total * 100).round(1),
    })

    # Rich table
    t = Table(
        title=f"[bold]{question_code}: {label}[/bold]\nn = {total:,}",
        box=box.SIMPLE_HEAVY,
        show_footer=True,
    )
    t.add_column("Answer", style="dim", footer="Total", min_width=35)
    t.add_column("n", justify="right", footer=f"{total:,}")
    t.add_column("%", justify="right", footer="100.0%")

    bar_max = counts.max()
    for _, row in result.iterrows():
        bar_len = int(row["%"] / 100 * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        t.add_row(str(row["Answer"]), f"{int(row['n']):,}", f"{row['%']:.1f}%  {bar}")

    console.print(t)

    if show_chart:
        _bar_chart(result["Answer"], result["%"], title=f"{question_code}: {label}", xlabel="% of respondents")

    if return_df:
        return result


# %%
frequency_table(df=df, question_code="Q1", questions=questions, show_chart=True)


# %%
# ─────────────────────────────────────────────────────────────────────────────
# Frequency table for multi-select items
# ─────────────────────────────────────────────────────────────────────────────

def multi_select_table(
    df: pd.DataFrame,
    question_code: str,
    questions: dict,
    sort_by: str = "count",          # "count" | "options" (order in dict)
    exclude_options: Optional[list] = None,
    show_chart: bool = False,
    return_df: bool = False,
) -> Optional[pd.DataFrame]:
    """
    Print a formatted frequency table for a multi-select question.

    Multi-select columns must be registered in questions[code]["cols"]
    as {short_label: column_name} pairs (see build_question_dict).

    Selected % is calculated as share of all respondents (not just those who answered).
    """
    meta = questions.get(question_code, {})
    cols_map = meta.get("cols", {})
    label = meta.get("label", question_code)

    if not cols_map:
        console.print(f"[red]No multi-select columns registered for {question_code}.[/red]")
        return None

    n_respondents = len(df)
    rows = []
    for short_label, col in cols_map.items():
        if exclude_options and short_label in exclude_options:
            continue
        if col not in df.columns:
            continue
        # Support both old format ("Selected"/"NotSelected" strings)
        # and new encoded format (1/0 integers)
        col_series = df[col]
        if pd.api.types.is_numeric_dtype(col_series):
            n_selected = (pd.to_numeric(col_series, errors="coerce") == 1).sum()
        else:
            n_selected = (col_series.astype(str).str.lower() == "selected").sum()
        rows.append({"Option": short_label, "n": int(n_selected), "%": round(n_selected / n_respondents * 100, 1)})

    result = pd.DataFrame(rows)
    if sort_by == "count":
        result = result.sort_values("%", ascending=False)

    t = Table(
        title=f"[bold]{question_code}: {label}[/bold]\n(Multiple answers allowed — % of n = {n_respondents:,})",
        box=box.SIMPLE_HEAVY,
    )
    t.add_column("Option", style="dim", min_width=35)
    t.add_column("n", justify="right")
    t.add_column("%", justify="right")

    bar_max = result["%"].max() if len(result) else 1
    for _, row in result.iterrows():
        bar_len = int(row["%"] / 100 * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        t.add_row(str(row["Option"]), f"{int(row['n']):,}", f"{row['%']:.1f}%  {bar}")

    console.print(t)

    if show_chart:
        _bar_chart(result["Option"], result["%"], title=f"{question_code}: {label}", xlabel="% of respondents")

    if return_df:
        return result


# %%
multi_select_table(df=df, question_code="Q3", questions=questions, show_chart=True)
