# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
# ---

# %% [markdown]
# # Automated significance tests for Custom Surveys

# %%
# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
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
# The significance test function will try to automatically detect the right type of test to use.
# The pairwise text is useful to test significance of all crosstabs by a certain variable.

# %%
def significance_test(
    df: pd.DataFrame,
    question_code: str,
    by_code: str,
    questions: dict,
    demographics: dict,
    alpha: float = 0.05,
    exclude_values: Optional[list] = None,
    exclude_by_values: Optional[list] = None,
) -> dict:
    """
    Run the appropriate significance test based on data type.

    Decision logic
    --------------
    - Numeric target + 2 groups:   Mann–Whitney U
    - Numeric target + 3+ groups:  Kruskal–Wallis (non-parametric ANOVA)
    - Categorical target:          Chi-squared (with Cramér's V effect size)

    Returns a dict with test statistics for programmatic use.
    """
    all_meta = {**questions, **demographics}
    q_meta  = all_meta.get(question_code, {})
    by_meta = all_meta.get(by_code, {})

    q_col  = q_meta.get("col")
    by_col = by_meta.get("col")
    q_num  = f"{question_code}_num"

    q_label  = q_meta.get("label", question_code)
    by_label = by_meta.get("label", by_code)

    tmp = df.dropna(subset=[c for c in [q_col, by_col, q_num if q_num in df.columns else q_col] if c and c in df.columns]).copy()
    if exclude_values and q_col:
        tmp = tmp[~tmp[q_col].isin(exclude_values)]
    if exclude_by_values and by_col:
        tmp = tmp[~tmp[by_col].isin(exclude_by_values)]

    use_numeric = q_num in df.columns and df[q_num].notna().any()

    result = {}

    if use_numeric and by_col in tmp.columns:
        groups = [g[q_num].dropna().values for _, g in tmp.groupby(by_col)]
        groups = [g for g in groups if len(g) >= 5]
        group_names = [name for name, g in tmp.groupby(by_col) if len(g[q_num].dropna()) >= 5]

        if len(groups) < 2:
            console.print("[yellow]Not enough groups for a significance test.[/yellow]")
            return {}

        if len(groups) == 2:
            stat, p = mannwhitneyu(groups[0], groups[1], alternative="two-sided")
            test_name = "Mann–Whitney U"
            result = {"test": test_name, "statistic": stat, "p_value": p}
        else:
            stat, p = stats.kruskal(*groups)
            test_name = "Kruskal–Wallis H"
            result = {"test": test_name, "statistic": stat, "p_value": p}

        sig = p < alpha
        means = tmp.groupby(by_col)[q_num].agg(["mean", "median", "count"]).round(2)

        t = Table(
            title=f"[bold]{test_name}[/bold]\n{q_label}  ×  {by_label}",
            box=box.SIMPLE_HEAVY,
        )
        t.add_column("Group", style="dim")
        t.add_column("n", justify="right")
        t.add_column("Mean", justify="right")
        t.add_column("Median", justify="right")

        for grp, row in means.iterrows():
            t.add_row(str(grp), f"{int(row['count'])}", f"{row['mean']:.2f}", f"{row['median']:.2f}")

        console.print(t)
        verdict_color = "red" if sig else "green"
        console.print(
            f"[bold]{test_name}:[/bold]  statistic = {stat:.3f}  |  p = {p:.4f}  |  "
            f"[{verdict_color}]{'✓ Significant' if sig else '✗ Not significant'} at α = {alpha}[/{verdict_color}]"
        )

    else:
        # Chi-squared
        if not q_col or not by_col:
            console.print("[red]Missing columns for Chi-squared test.[/red]")
            return {}
        ct = pd.crosstab(tmp[q_col], tmp[by_col])
        chi2, p, dof, _ = chi2_contingency(ct)

        n = ct.values.sum()
        cramers_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))

        sig = p < alpha
        result = {"test": "Chi-squared", "chi2": chi2, "p_value": p, "dof": dof, "cramers_v": cramers_v}

        verdict_color = "red" if sig else "green"
        console.print(
            Panel(
                f"[bold]Chi-squared test:[/bold]  χ²({dof}) = {chi2:.3f}  |  p = {p:.4f}  |  "
                f"Cramér's V = {cramers_v:.3f}\n"
                f"[{verdict_color}]{'✓ Significant' if sig else '✗ Not significant'} at α = {alpha}[/{verdict_color}]\n\n"
                f"Effect size guide:  V < 0.10 negligible · 0.10–0.20 small · 0.20–0.40 medium · > 0.40 large",
                title=f"[bold]{question_code} × {by_code}[/bold]",
                expand=False,
            )
        )

    return result


def pairwise_significance(
    df: pd.DataFrame,
    question_code: str,
    by_code: str,
    questions: dict,
    demographics: dict,
    alpha: float = 0.05,
    correction: str = "bonferroni",   # "bonferroni" | "none"
) -> pd.DataFrame:
    """
    Run pairwise Chi-squared tests between all group pairs for a cross-tab.
    Useful for spotting which specific groups differ after an overall test is significant.

    Returns a DataFrame of pairwise p-values.
    """
    all_meta = {**questions, **demographics}
    q_col  = all_meta[question_code].get("col")
    by_col = all_meta[by_code].get("col")

    tmp = df[[q_col, by_col]].dropna()
    groups = tmp[by_col].unique()
    n_comparisons = len(groups) * (len(groups) - 1) / 2

    results = []
    for i, g1 in enumerate(groups):
        for g2 in groups[i + 1:]:
            sub = tmp[tmp[by_col].isin([g1, g2])]
            ct = pd.crosstab(sub[q_col], sub[by_col])
            try:
                chi2, p, dof, _ = chi2_contingency(ct)
                if correction == "bonferroni":
                    p_adj = min(p * n_comparisons, 1.0)
                else:
                    p_adj = p
                results.append({"Group A": g1, "Group B": g2, "χ²": round(chi2, 3),
                                "p (raw)": round(p, 4), "p (adj.)": round(p_adj, 4),
                                "Significant": "✓" if p_adj < alpha else "✗"})
            except Exception:
                pass

    result_df = pd.DataFrame(results)
    t = Table(
        title=f"[bold]Pairwise tests — {question_code} × {by_code}[/bold]  ({correction} correction)",
        box=box.SIMPLE_HEAVY,
    )
    for col in result_df.columns:
        t.add_column(col, justify="right" if col not in ("Group A", "Group B") else "left")
    for _, row in result_df.iterrows():
        t.add_row(*[str(v) for v in row.values])
    console.print(t)

    return result_df

