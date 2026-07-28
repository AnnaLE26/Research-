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
# # Loading Data for **Custom Surveys**: Version 1
#  
# Use this to load data from a custom survey by *Focaldata*.
# You need to have two files for this, either excel or CSV:
# > *1. A data sheet, containing encoded answers to all questions*\
# > *2. An encoding sheet, containing info on all questions and answer options*
#
# This version will provide you with an improved dataframe of the data to use for further analysis, as well as 
# dictionaries for both questions and demographics, containing all necessary information about them.
#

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
# Load data (data + encoding-system)
# ─────────────────────────────────────────────────────────────────────────────

def load_encoded_data(
    data_filepath: Union[str, Path],
    encoding_filepath: Union[str, Path],
    encoding: str = "utf-8-sig",
    sep: str = ",",
    decode: bool = True,
    verbose: bool = True,
) -> tuple:
    """
    Load a numerically-encoded survey file together with its encoding scheme,
    decode the integer codes back to answer-text labels, and return both the
    decoded DataFrame and a ready-to-use questions/demographics dict pair.

    REQUIREMENTS:
    - The data file has short column names (A1, Q1, Q2, Q3.O1 …)
    - All values are integers (numbers)
    - Multi-select columns use 1 / 0 (meaing selected / not selected)
    - A companion encoding file that maps every code → label

    Parameters
    ----------
    data_filepath     : path to the data file (.csv or .xlsx)                  -| [ideally add these files to your VSCode explorer by dragging them there, 
    encoding_filepath : path to the encoding/codebook file (.csv or .xlsx)     -| otherwise you'll need to use windows explorer paths]
                        Expected columns: question_code, question_type,
                                        question_text, response_code, response_text
    decode            : IMPORTANT!! - if True (default), replace integer codes with label strings (e.g. 1 -> Strongly disagree)
                        so the rest of the default toolkit works!! [please leave this as True if you use other functions of the default toolkit]
                        Manually set to False to keep raw integers (e.g. for direct regression).
    verbose           : prints a summary panel if set to True (is True by default)

    Returns the following
    -------
    df         : decoded DataFrame (columns renamed to short codes)
    questions  : question dict pre-populated with col/cols and scale, ready for
                build_question_dict() / add_numeric_scales() [skips the step of manually creating a dict with information on each question]
    demographics : same structure as questions dict but for demographic questions [prefixed with an 'A' in the data, instead of a 'Q']
    result table: Prints a table after loading to show overall data health and other info

    EXAMPLE USAGE (how you would use this in your own code)
    -------
        df, questions, demographics = load_encoded_data("data.xlsx", "encoding.xlsx")       # Add your filenames in the brackets
        questions = build_question_dict(df, questions)                                      # Attaches actual DataFrame column names to your questions, instead of having just Q1,...
        df = add_numeric_scales(df, questions)
        frequency_table(df, "Q1", questions)                                                # Example use - could be anything else as well, e.g. crosstab, significance test, etc.
    """
    data_path = Path(data_filepath)
    enc_path  = Path(encoding_filepath)

    # ── Load raw data ────────────────────────────────────────────────────────
    if data_path.suffix in (".xlsx", ".xls"):
        df = pd.read_excel(data_path)
    else:
        df = pd.read_csv(data_path, encoding=encoding, sep=sep)

    # ── Load encoding scheme ─────────────────────────────────────────────────
    if enc_path.suffix in (".xlsx", ".xls"):
        enc = pd.read_excel(enc_path)
    else:
        enc = pd.read_csv(enc_path, encoding=encoding, sep=sep)

    # Normalise column names in encoding file (strip whitespace, lower)
    enc.columns = enc.columns.str.strip().str.lower()
    # Expected: question_code, question_type, question_text, response_code, response_text

    # Fix mojibake (common when xlsx was saved with Windows-1252/latin-1 encoding)
    for col in ["question_text", "response_text"]:
        if col in enc.columns:
            enc[col] = enc[col].astype(str).apply(ftfy.fix_text)

    # ── Build lookup: {question_code: {response_code: response_text}} ────────
    code_to_label: dict = {}
    question_meta: dict = {}   # {question_code: {type, text, scale, options}}

    for q_code, grp in enc.groupby("question_code"):
        q_type = grp["question_type"].iloc[0]
        q_text = grp["question_text"].iloc[0]

        # Build code→label mapping (skip FreeText rows)
        rows = grp[grp["response_text"].str.strip().str.lower() != "freetext"]
        mapping = dict(zip(
            pd.to_numeric(rows["response_code"], errors="coerce"),
            rows["response_text"].str.strip()
        ))
        code_to_label[q_code] = mapping

        # Ordered scale = all non-DK/PNS responses in code order
        ordered = rows[~rows["response_text"].str.lower().isin(
            ["don't know", "dont know", "prefer not to say", "i don't know"]
        )].sort_values("response_code")
        scale = ordered["response_text"].str.strip().tolist()

        question_meta[q_code] = {
            "type":  q_type,  # "single_choice" or "multiple_choice"
            "text":  q_text,
            "scale": scale,
            "mapping": mapping,
        }

    # ── Decode the data columns ───────────────────────────────────────────────
    if decode:
        df = df.copy()
        for col in df.columns:
            if col == "respondent_id":
                continue
            col_upper = col.upper()
            if col_upper in code_to_label:
                mapping = code_to_label[col_upper]
                if df[col].dtype in [float, int] or pd.api.types.is_integer_dtype(df[col]):
                    df[col] = pd.to_numeric(df[col], errors="coerce").map(mapping)
            elif col in code_to_label:
                mapping = code_to_label[col]
                if df[col].dtype in [float, int] or pd.api.types.is_integer_dtype(df[col]):
                    df[col] = pd.to_numeric(df[col], errors="coerce").map(mapping)

    # ── Detect weight column ─────────────────────────────────────────────────
    weight_col = next((c for c in df.columns if c.strip().lower() == "weight"), None)
    df.attrs["weight_col"] = weight_col

    # ── Build questions / demographics dicts ─────────────────────────────────
    questions:    dict = {}
    demographics: dict = {}

    # Group multi-choice sub-columns by their parent code (e.g. Q3 for Q3.O1)
    parent_options: dict = {}  # parent_code → {short_label: option_col}
    for q_code, meta in question_meta.items():
        if meta["type"] == "multiple_choice":
            # parent is everything before the first dot: "Q3.O1" → "Q3"
            parent = q_code.split(".")[0] if "." in q_code else q_code
            if parent not in parent_options:
                parent_options[parent] = {}
            # Use option suffix as key ("O1", "O2" …) — skip text_entry cols
            if "text_entry" not in q_code.lower():
                option_suffix = q_code.split(".", 1)[1] if "." in q_code else q_code
                # Label = the pipe-separated option text after "|"
                opt_text = meta["text"]
                if " | " in opt_text:
                    short = opt_text.split(" | ", 1)[1].strip()[:50]
                else:
                    short = option_suffix
                parent_options[parent][short] = option_suffix  # used by build_question_dict

    for q_code, meta in question_meta.items():
        if meta["type"] == "multiple_choice":
            continue  # handled via parent_options below
        if "text_entry" in q_code.lower():
            continue

        entry = {
            "label": meta["text"].split("\t")[0][:80],
            "type":  "single",
            "scale": meta["scale"],
            "col":   None,
        }
        dest = demographics if q_code.upper().startswith("A") else questions
        dest[q_code] = entry

    # Add multi-select parent questions
    for parent, opts in parent_options.items():
        # Get label from first option's question_text (strip the option part)
        first_key = next(iter(question_meta))
        for k, v in question_meta.items():
            if k.startswith(parent + ".") and v["type"] == "multiple_choice":
                raw_text = v["text"]
                parent_label = raw_text.split(" | ")[0].strip()[:80] if " | " in raw_text else raw_text[:80]
                break
        else:
            parent_label = parent

        questions[parent] = {
            "label":   parent_label,
            "type":    "multi",
            "options": opts,   # {option_text: "O1"} for new-format build_question_dict
            "cols":    {},
        }

    if verbose:
        missing_pct = df.isnull().mean().mean() * 100
        weight_note = (
            f"\n[bold]Weights:[/bold]     '{weight_col}' detected"
            if weight_col else "\n[bold]Weights:[/bold]     none detected"
        )
        panel_text = (
            f"[bold]File:[/bold]        {data_path.name}\n"
            f"[bold]Encoding:[/bold]    {enc_path.name}\n"
            f"[bold]Respondents:[/bold] {len(df):,}\n"
            f"[bold]Questions:[/bold]   {len(questions)} survey  +  {len(demographics)} demographic\n"
            f"[bold]Decoded:[/bold]     {'yes – integer codes → labels' if decode else 'no – raw integers kept'}\n"
            f"[bold]Missing:[/bold]     {missing_pct:.1f}% of all cells"
            f"{weight_note}\n"
        )
        console.print(Panel(panel_text, title="[cyan]Encoded Data Loaded[/cyan]", expand=False))

    return df, questions, demographics


# %% [markdown]
# ## Below are codeblocks that can be reused by changing the files the program uses in the cell righ below this one.
# > *Insert your file names and execute the codeblock. Afterwards you can use the other cells to check your data.*

# %%
# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────

"""
EXAMPLE USAGE
    -------
        df, questions, demographics = load_encoded_data("data.xlsx", "encoding.xlsx")       # Add your filenames in the brackets
        questions = build_question_dict(df, questions)                                      # Attaches actual DataFrame column names to your questions
        df = add_numeric_scales(df, questions)
        frequency_table(df, "Q1", questions)                                                # Example use - could be anything else as well, e.g. crosstab, significance test, etc.
"""

df, questions, demographics = load_encoded_data(data_filepath="data (1).xlsx", encoding_filepath="encoding_scheme.xlsx")


# %% [markdown]
# After loading the data, it is important to populate the questions and demographics dictionaries further so that they work with other functions.

# %%
# ─────────────────────────────────────────────────────────────────────────────
# Execute the following function so that you can ues it to further build 
# questions and demographics dictionaries
# ─────────────────────────────────────────────────────────────────────────────

def build_question_dict(
    df: pd.DataFrame,
    questions: dict,
) -> dict:
    """
    Attach actual DataFrame column names to your question definitions.

    Each entry in `questions` should look like one of:

        "Q1": {
            "label":   "Familiarity with biological innovations",
            "type":    "single",          # "single" | "multi" | "open"
            "scale":   ["Not at all familiar", "Barely familiar", ...],  # ordered!
            "col":     None,              # auto-filled by this function
        },

        "Q3": {
            "label": "Most important aspects (multi-select)",
            "type":  "multi",
            "options": {                  # short label → substring to match in column name
                "Safety testing":     "Sicherheit",
                "Environment":        "Umweltauswirkungen",
                "Labelling":          "gekennzeichnet",
                # …
            },
            "cols":  {},                  # auto-filled
        },

    Demographic entries follow the same structure but should live in a separate `demographics` dict.

    Returns the same dict with `col` / `cols` keys filled in.
    """
    for code, meta in questions.items():
        if meta["type"] in ("single", "open"):
            if code in df.columns:
                meta["col"] = code
            else:
                prefix = code + " "
                matched = [c for c in df.columns if c.startswith(prefix) and "text entry" not in c.lower()]
                if matched:
                    meta["col"] = matched[0]
        elif meta["type"] == "multi":
            meta["cols"] = {}
            for short_label, search_str in meta.get("options", {}).items():
                # format: option columns named like "Q3.O1", "Q3.O2" etc.
                # search_str should be the option suffix (e.g. "O1") or a substring

                # for the old long-column-name format.
                new_fmt_col = f"{code}.{search_str}"
                if new_fmt_col in df.columns:
                    meta["cols"][short_label] = new_fmt_col
                else:
                    prefix = code + " "
                    matched = [
                        c for c in df.columns
                        if c.startswith(prefix) and search_str in c and "text entry" not in c.lower()
                    ]
                    if matched:
                        meta["cols"][short_label] = matched[0]
    return questions


# %%
# ─────────────────────────────────────────────────────────────────────────────
# Build questions and demographics dicts - IMPORTANT !!!
# ─────────────────────────────────────────────────────────────────────────────

questions = build_question_dict(df=df, questions=questions)
demographics = build_question_dict(df=df, questions=demographics)

# %%
# ─────────────────────────────────────────────────────────────────────────────
# Check which questions were detected
# ─────────────────────────────────────────────────────────────────────────────

for code, meta in {**questions, **demographics}.items():
    col = meta.get("col") or list(meta.get("cols", {}).values())
    print(f"{code:8}  {meta['type']:8}  col={col}  label={meta['label'][:60]}")

# %%
# ─────────────────────────────────────────────────────────────────────────────
# Check the scale of a specific question
# Adjust the question code to adjust which question you are inspecting
# IMPORTANT: If inspecting a multi-select: change "scale" to "options"
# ─────────────────────────────────────────────────────────────────────────────

for i, answer in enumerate(questions["Q1"]["scale"], 1):
    print(f"  {i}. {answer}")

# %%
# ─────────────────────────────────────────────────────────────────────────────
# Raw value counts for any column ordered by scale
# (For multi-select, check the one after the next block)
# ─────────────────────────────────────────────────────────────────────────────

scale = questions["Q4"]["scale"]
df["Q4"].value_counts().reindex(scale + ["Don't know", "Prefer not to say"])

# %%
# ─────────────────────────────────────────────────────────────────────────────
# Detect columns that didn't decode properly. Text_entry can be ignored as it
# is not encoded te begin with
# ─────────────────────────────────────────────────────────────────────────────

null_cols = df.isnull().mean()
null_cols[null_cols > 0.5].sort_values(ascending=False)

# %%
# ─────────────────────────────────────────────────────────────────────────────
# Check multi-select columns, as they work differently to single-select
# ─────────────────────────────────────────────────────────────────────────────

for label, col in questions["Q3"]["cols"].items():
    n = (df[col] == "Selected").sum()
    print(f"  {col:12}  {label[:45]:45}  selected={n} ({n/len(df)*100:.1f}%)")

# %%
# ─────────────────────────────────────────────────────────────────────────────
# Check demographics distribution
# ─────────────────────────────────────────────────────────────────────────────

df["A1"].value_counts()

# %%
# ─────────────────────────────────────────────────────────────────────────────
# Preview a few rows of the decoded data
# ─────────────────────────────────────────────────────────────────────────────

q_cols = [m["col"] for m in questions.values() if m.get("col")]
df[q_cols].head()

# %% [markdown]
# ## Make loaded data available across files
# So to not load data in every single script/notebook, we can dump the loaded data into specific files. Other scripts/notebooks can import\
# the data from those files, instead of having to load them again.\
# **You can run this in any file at any point! The files will get updated accordingly with the new data**\
# E.g., you could filter respondents in one file, run this code to save the filtered data, then load it in another file.

# %%
# ─────────────────────────────────────────────────────────────────────────────
# Save all data (dataframe + dicts)
# Make sure to change WORKSPACE to your workspace folder path
# ─────────────────────────────────────────────────────────────────────────────

import pickle

WORKSPACE = Path(r"C:/Users/RobertBracht/python_test02") # Windows
# WORKSPACE = Path("/Users/you/your-project-folder")     # Mac/Linux

with open(WORKSPACE / "survey_data.pkl", "wb") as f:
    pickle.dump({"df": df, "questions": questions, "demographics": demographics}, f)

print("Saved.")



# %% [markdown]
#
# To load this data in any other file, add the following to the other file - ideally right after importing all libraries.
#
# import pickle
#
# WORKSPACE = Path(r"C:\Users\RobertBracht\python_test02") # Windows\
# WORKSPACE = Path("/Users/you/your-project-folder")     # Mac/Linux
#
# with open(WORKSPACE / "survey_data.pkl", "rb") as f:\
#     data = pickle.load(f)\
#
# df           = data["df"]\
# questions    = data["questions"]\
# demographics = data["demographics"]


# %%
from rich import print
print(demographics)
