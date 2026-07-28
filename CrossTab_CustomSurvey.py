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
# # Crosstabulation for Custom Surveys
#
# This file expects a dataframe, questions dict and demographics dict.\
# See the "LoadData_CustomSurvey" notebook on how to obtain this data.\
# Afte the next codeblock, there will be a cell to load the data from files.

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
# The following codeblock adds a useful helper-function that will be able to produce a clean and usable chart of any crosstab.\
# It needs to be executed, otherwise the crosstab function might throw an error.\
# Incase you would like to modify how the chart looks, please make the changes in this helper function.

# %%
def _grouped_bar_chart(pct_df: pd.DataFrame, title: str, by_label: str):
    """Grouped bar chart for cross-tab results."""
    n_groups = len(pct_df.index)
    n_bars   = len(pct_df.columns)
    fig, ax  = plt.subplots(figsize=(max(8, n_bars * 1.8), max(5, n_groups * 0.8)))

    x = np.arange(n_bars)
    width = 0.8 / n_groups
    palette = plt.cm.tab10(np.linspace(0, 0.9, n_groups))

    for i, (row_label, row) in enumerate(pct_df.iterrows()):
        offset = (i - n_groups / 2 + 0.5) * width
        bars = ax.bar(x + offset, row.values, width=width * 0.9,
                    label=str(row_label)[:40], color=palette[i])

    ax.set_xticks(x)
    ax.set_xticklabels([str(c)[:30] for c in pct_df.columns], rotation=25, ha="right", fontsize=9)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_ylabel("% of group")
    ax.set_xlabel(by_label)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(title="Answer", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.show()


# %% [markdown]
# The next codeblock defines the crosstab function in order to use it later on.

# %%
def crosstab(
    df: pd.DataFrame,
    question_code: str,
    by_code: str,
    questions: dict,
    demographics: dict,
    normalize: str = "columns",   # "columns" = col % | "rows" = row % | "all" = total %
    exclude_values: Optional[list] = None,
    exclude_by_values: Optional[list] = None,
    show_significance: bool = True,
    show_chart: bool = False,
    return_df: bool = False,
) -> Optional[pd.DataFrame]:
    """
    Cross-tabulate a survey question against a demographic or another question.

    Parameters
    ----------
    normalize        : direction of percentage calculation
    show_significance: add Chi² p-value in the title
    """
    all_meta = {**questions, **demographics}

    q_meta = all_meta.get(question_code, {})
    by_meta = all_meta.get(by_code, {})
    q_col = q_meta.get("col")
    by_col = by_meta.get("col")

    if not q_col or q_col not in df.columns:
        console.print(f"[red]Column for {question_code} not found.[/red]")
        return None
    if not by_col or by_col not in df.columns:
        console.print(f"[red]Column for {by_code} not found.[/red]")
        return None

    q_label  = q_meta.get("label", question_code)
    by_label = by_meta.get("label", by_code)
    q_scale  = q_meta.get("scale", [])
    by_scale = by_meta.get("scale", [])

    weight_col = df.attrs.get("weight_col")
    cols_to_keep = [q_col, by_col] + ([weight_col] if weight_col and weight_col in df.columns else [])
    tmp = df[cols_to_keep].dropna()
    if exclude_values:
        tmp = tmp[~tmp[q_col].isin(exclude_values)]
    if exclude_by_values:
        tmp = tmp[~tmp[by_col].isin(exclude_by_values)]

    weights = tmp[weight_col] if weight_col and weight_col in tmp.columns else None
    ct = (
        pd.crosstab(tmp[q_col], tmp[by_col], values=weights, aggfunc="sum").round(1).fillna(0)
        if weights is not None
        else pd.crosstab(tmp[q_col], tmp[by_col])
    )
    if weights is not None:
        console.print(f"[dim]  Weighted by '{weight_col}'[/dim]")

    # Apply scale ordering
    if q_scale:
        row_order = [r for r in q_scale if r in ct.index]
        extras = [r for r in ct.index if r not in row_order]
        ct = ct.reindex(row_order + extras).dropna(how="all")
    if by_scale:
        col_order = [c for c in by_scale if c in ct.columns]
        extras = [c for c in ct.columns if c not in col_order]
        ct = ct[col_order + extras]

    # Chi² test
    chi2_p = None
    if show_significance and ct.shape[0] > 1 and ct.shape[1] > 1:
        try:
            chi2, chi2_p, dof, _ = chi2_contingency(ct)
        except Exception:
            chi2_p = None

    # Normalize
    if normalize == "columns":
        pct = ct.div(ct.sum(axis=0), axis=1) * 100
    elif normalize == "rows":
        pct = ct.div(ct.sum(axis=1), axis=0) * 100
    else:
        pct = ct / ct.values.sum() * 100

    sig_str = ""
    if chi2_p is not None:
        sig_str = f"  |  χ²(df={dof}) p = {chi2_p:.3f}  {'⚠ sig.' if chi2_p < 0.05 else '(n.s.)'}"

    # Build Rich table
    t = Table(
        title=f"[bold]{question_code} * {by_code}[/bold]\n{q_label}  *  {by_label}{sig_str}",
        box=box.SIMPLE_HEAVY,
    )
    t.add_column("Answer", style="dim", min_width=30)
    col_totals = ct.sum(axis=0)
    weighted   = weights is not None
    for c in pct.columns:
        n_str = f"{col_totals[c]:,.0f}" if weighted else f"{int(col_totals[c]):,}"
        t.add_column(f"{c}\n(n={n_str}{'w' if weighted else ''})", justify="right")
    t.add_column("Total\n", justify="right")

    row_totals = ct.sum(axis=1)
    grand_total = ct.values.sum()
    for answer in pct.index:
        row = [str(answer)]
        for c in pct.columns:
            n_val = ct.loc[answer, c]
            p_val = pct.loc[answer, c]
            n_str = f"{n_val:,.0f}" if weighted else f"{int(n_val)}"
            row.append(f"{p_val:.1f}%\n[dim](n={n_str})[/dim]")
        rt = row_totals[answer]
        rp = rt / grand_total * 100
        row.append(f"{rp:.1f}%\n[dim](n={rt})[/dim]")
        t.add_row(*row)

    console.print(t)

    if show_chart:
        _grouped_bar_chart(pct, title=f"{question_code} * {by_code}: {q_label}", by_label=by_label)

    if return_df:
        return pct


# %% [markdown]
# Finally, an example on how to use the crosstab function. Again, please make sure to have the necessary dataframe, questions dict and demographics dict,\
# available from the LoadData_CustomSurvey file.

# %%
"""
Adjust the question_code and by_code to any code that you want to inspect.
Refer to the questions and demographics dictionaries to find out which code reflects which property.
"""

crosstab(df=df, question_code="Q1", by_code="A5", questions=questions, demographics=demographics, show_chart=True)
