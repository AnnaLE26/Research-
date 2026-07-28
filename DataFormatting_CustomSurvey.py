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
# # Editing and formatting data for Custom Surveys
# The following function are useful but not always necessary additions\
# to edit your data, e.g. changing text scales to numeric scales.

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


# %%
def recode_groups(
        df: pd.DataFrame,
        question_code: str,
        groups: dict,
        new_code: str,
        new_label: str,
        questions: dict,
        demographics: dict,
        keep_ungrouped: bool = False,
) -> tuple:
    """
    Collapse answer options into named groups and register the result as a
    new question/demographic so it works seamlessly with all analysis functions.

    Parameters
    ----------
    question_code : source question to group (e.g. "Q4" or "age")
    groups        : dict mapping new group label -> list of original anwer strings
                    e.g. {
                        "Positive": ["Somewhat agree", "Strongly agree"],
                        "Negative": ["Somewhat disagree", Strongly disagree"],
                    }
    new_code      : short code for the new grouped variable (e.g. "Q4_grp")
    new_label     : human-readable lable shown in output tables
    questions     : the questions dict - updated in place and returned
    demographics  : the demographics dict - updated in place and returned
    keep_ungrouped: if True, values not covered by any group are kept as-is
                    if False (default), they become NaN (useful to drop "Don't know" / middle options from a pos/neg split)
    
    Returns
    -------
    df, questions, demographics - all three updated

    Examples
    --------
    ### Age Grouping ### 
    df, questions, demographics = recode_groups(
        df, "age", {
        "18-34": ["18-24 years", "25-34 years"],
        "35-54": ["35-44 years", "45-54 years"],
        "55+":   ["55-64 years", "65+ years"],
    },
    new_code="age_grp", new_label="Age group (collapsed)",
    questions=questions, demographics=demographics,
    )

    ### Sentiment grouping — then cross-tab the sentiment split against another question ###
    df, questions, demographics = recode_groups(
        df, "Q4", {
            "Positive": ["Somewhat agree", "Strongly agree"],
            "Negative": ["Somewhat disagree", "Strongly disagree"],
        },
        new_code="Q4_sent", new_label="Q4 Sentiment",
        questions=questions, demographics=demographics,
        keep_ungrouped=False,   # drops "Neutral", "Don't know", "Prefer not to say" from analysis
    )

    crosstab(df, "Q1", "Q4_sent", questions, demographics)
    """

    all_meta = {**questions, **demographics}
    source = all_meta.get(question_code, {})
    src_col = source.get("col")

    if not src_col or src_col not in df.columns:
        console.print(f"[red]Source column for '{question_code}' not found.[/red]")
        return df, questions, demographics
    
    # Build answer -> group label mapping
    mapping = {}
    for group_label, answers in groups.items():
        for answer in answers:
            mapping[answer] = group_label

    # Apply
    df = df.copy()
    df[new_code] = df[src_col].map(mapping)
    if keep_ungrouped:
        # Fill NaN
        df[new_code] = df[new_code].fillna(df[src_col])

    # Register as a new entry in the right dict
    new_meta = {
        "label": new_label,
        "type": "single",
        "scale": list(groups.keys()),
        "col": new_code,
    }

    # Put in same dict as the source question
    if question_code in demographics:
        demographics[new_code] = new_meta
    else:
        questions[new_code] = new_meta

    # Summary
    counts = df[new_code].value_counts()
    t = Table(
        title=f"[bold]Grouped variable created: {new_code}[/bold]\n{new_label}",
        box=box.SIMPLE_HEAVY,
    )
    t.add_column("Group", style="dim")
    t.add_column("n", justify="right")
    t.add_column("Source answers", style="dim")
    for group_label, answers in groups.items():
        n = counts.get(group_label, 0)
        t.add_row(group_label, f"{n:,}", ", ".join(a[:40] for a in answers))
    if not keep_ungrouped:
        n_dropped = df[new_code].isna().sum()
        if n_dropped:
            t.add_row("[dim]dropped (NaN)[/dim]", f"[dim]{n_dropped:,}[/dim]", "[dim]not mapped to any group[/dim]")
    console.print(t)

    return df, questions, demographics


# %%
recode_groups(df=df, question_code="A2", groups={
    "Youngest": ["18 - 24"],
    "Oldest": ["65+"],
},
new_code="A2_OldestYoungest", new_label="Oldest and youngest respondents",
questions=questions, demographics=demographics)


# %%
# ─────────────────────────────────────────────────────────────────────────────
# Mark columns as reversed - this will help recoding them accordingly later
# ─────────────────────────────────────────────────────────────────────────────

def set_reverse(questions: dict, codes: list) -> dict:
    """
    Mark one or more questions as having a reversed Likert scale.
    Call this after load_encoded_data() and before add_numeric_scales().

    Parameters
    ----------
    codes : list of question codes to reverse, e.g. ["Q2", "Q5"]

    Example
    -------
        questions = set_reverse(questions, ["Q2", "Q5"])
        df = add_numeric_scales(df, questions)
    """
    for code in codes:
        if code in questions:
            questions[code]["reverse"] = True
            scale = questions[code].get("scale", [])
            if scale:
                console.print(
                    f"[cyan]{code}[/cyan] marked as reversed\n"
                    f"  [dim]1 = '{scale[-1][:60]}'\n"
                    f"  {len(scale)} = '{scale[0][:60]}'[/dim]"
                )
        else:
            console.print(f"[yellow]Warning: '{code}' not found in questions dict.[/yellow]")
    return questions


# %%
# ─────────────────────────────────────────────────────────────────────────────
# Automatically transform labels into numeric scales.
# Run set_reverse() first if you have reversed scales in at least one question
# ─────────────────────────────────────────────────────────────────────────────

def add_numeric_scales(df: pd.DataFrame, questions: dict) -> pd.DataFrame:
    """
    Auto-create numeric versions of ordered-scale questions.

    Works with both data formats:
    - Old format (text labels in cells): maps each label to its 1-based position
        in the scale list.
    - New encoded format (integers kept after load_encoded_data with decode=False):
        the column already holds integers, so they are used directly.
    - New encoded format with decode=True: values are text labels again, so the
        scale-order mapping applies just like the old format.

    Add  "reverse": True  to any question definition to flip the numeric
    encoding so that the first scale item = highest score.  Useful when a
    scale runs from positive to negative (e.g. "Strongly agree" → 1 in the
    raw data but you want it to score 5). Use set_reverse() for this!!

    The created column is named  <code>_num.
    When reverse=True a second column  <code>_num_r  is also created so both
    directions are available simultaneously.
    """
    df = df.copy()
    for code, meta in questions.items():
        if meta.get("type") == "single" and meta.get("col"):
            col = meta["col"]
            if col not in df.columns:
                continue
            scale = meta.get("scale", [])
            n = len(scale)
            sample = df[col].dropna()

            # Detect whether the column already holds raw integers
            already_numeric = (
                pd.api.types.is_numeric_dtype(df[col]) and
                not df[col].apply(lambda x: isinstance(x, str)).any()
            )

            if already_numeric:
                # Raw integer column — use directly
                df[f"{code}_num"] = pd.to_numeric(df[col], errors="coerce")
                if meta.get("reverse") and n:
                    df[f"{code}_num_r"] = (n + 1) - df[f"{code}_num"]
            elif scale:
                # Text-label column — map via scale order
                fwd_mapping = {answer: i + 1 for i, answer in enumerate(scale)}
                df[f"{code}_num"] = df[col].map(fwd_mapping)
                if meta.get("reverse"):
                    rev_mapping = {answer: n - i for i, answer in enumerate(scale)}
                    df[f"{code}_num_r"] = df[col].map(rev_mapping)
                    console.print(
                        f"[dim]  {code}_num  = forward (1='{scale[0][:30]}...')\n"
                        f"  {code}_num_r = reversed (1='{scale[-1][:30]}...')[/dim]"
                    )
    return df


# %%
# ─────────────────────────────────────────────────────────────────────────────
# Pass a dictionary with defined filters to filter respondents.
# You might want to save this data to a pickle file after filtering to use in other files
# ─────────────────────────────────────────────────────────────────────────────

def filter_respondents(
    df: pd.DataFrame,
    filters: dict,
    questions: dict,
    demographics: dict,
) -> pd.DataFrame:
    """
    Filter the DataFrame to a subset of respondents.

    Parameters
    ----------
    filters : dict mapping question/demo code → list of allowed values
            e.g. {"gender": ["Female"], "Q1": ["Very familiar", "Somewhat familiar"]}

    Returns filtered DataFrame with a summary printed.
    """
    all_meta = {**questions, **demographics}
    mask = pd.Series([True] * len(df), index=df.index)
    for code, allowed in filters.items():
        meta = all_meta.get(code, {})
        col = meta.get("col")
        if col and col in df.columns:
            mask &= df[col].isin(allowed)

    filtered = df[mask].copy()
    console.print(
        f"[cyan]Filter applied:[/cyan] {len(filtered):,} of {len(df):,} respondents retained "
        f"({len(filtered)/len(df)*100:.1f}%)"
    )
    return filtered
