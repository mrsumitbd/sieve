"""
pages/2_About_the_Detector.py

Information about the agent-authored code detector built into SIEVE.
"""

import streamlit as st
import pandas as pd

from sieve.models.agent_detector import HF_REPO_ID, HF_REVISION, HF_SUBFOLDER, LIMITATIONS

st.set_page_config(
    page_title="SIEVE — About the Detector",
    page_icon="🔬",
    layout="wide",
)

st.title("🤖 About the Agent-Authored Code Detector")
st.caption("P(agent-authored) for every extracted code snippet, with the reasons behind each score")
st.divider()

# ── Overview ──────────────────────────────────────────────────────────────────

st.subheader("Overview")
st.markdown(f"""
With **Annotate Agent Score** on, SIEVE gives each extracted function and class an
`agent_score`: P(agent-authored), the detector's estimated probability that an AI
coding agent wrote the snippet. It is a probability, not a label.

Every score comes with its reasons: the named characteristics of the snippet that
moved the score most (`agent_score_reasons`), and the share that the deep model adds
on top of them (`agent_score_deep_model`).

The detector is public on the Hugging Face Hub:
[{HF_REPO_ID}/{HF_SUBFOLDER}](https://huggingface.co/{HF_REPO_ID}/tree/{HF_REVISION}/{HF_SUBFOLDER}).
SIEVE downloads a pinned revision (`{HF_REVISION[:7]}`) and checks every file
against its SHA-256 sum.
""")

st.divider()

# ── How it works ──────────────────────────────────────────────────────────────

st.subheader("How it works")
st.markdown("""
```
Code snippet
   │
   ├── Deep model: UniXcoder encoder (contrastive training) → its own score
   │
   └── About 35 named characteristics (comment style, name length, nesting,
       error handling, type hints, const, auto, ...)
                 ↓
One gradient-boosted tree model per language, on the characteristics and the deep model's score
                 ↓
agent_score ∈ [0, 1]  +  points per characteristic (TreeSHAP)
```

The points are exact: on the log-odds scale, a base value plus the points of every
characteristic plus the deep model's points equals the score. Positive points push
towards agent-authored, negative towards human. They explain the detector's
decision, not who wrote the code.

The deep model reads at most 508 code tokens; longer snippets are scored on their
first 508 by the deep model (`agent_score_truncated` is true), while the
characteristics always cover the whole snippet.
""")

st.markdown("**Characteristics that matter most**, by their average share of the explanation "
            "(tree model on the characteristics alone):")
top = {
    "Language":   ["Python", "JavaScript", "Java", "C++"],
    "Strongest characteristics": [
        "type hints, f-strings, comments ending with a full stop, variety of tokens, old string formatting",
        "const, blank lines, optional chaining or ??, average line length, calls",
        "words per name, blank lines, average line length, conditions, lambdas and method references",
        "blank lines, conditions, const, name length, checks for missing values",
    ],
}
st.dataframe(pd.DataFrame(top), width="stretch", hide_index=True)

st.divider()

# ── Training Data ─────────────────────────────────────────────────────────────

st.subheader("Training Data")
st.markdown("41,504 snippets from 5,254 repositories, half human and half agent-authored "
            "within each language and kind (function or class).")

data = {
    "Language":            ["Python", "JavaScript", "Java", "C++"],
    "Functions per side":  [4208, 4739, 3403, 2990],
    "Classes per side":    [2289, 798, 1726, 599],
}
st.dataframe(pd.DataFrame(data), width="stretch", hide_index=True)

st.markdown("""
- **Human:** functions and classes extracted with SIEVE from the last commit before
  29 June 2021 (the GitHub Copilot preview) of about 1,300 repositories.
- **Agent-authored:** functions and classes from commits made by AI coding agents
  (2025 onward), test files excluded, at most 20 per repository and kind. Claude
  agents account for half or more of them.
""")

st.divider()

# ── Performance ───────────────────────────────────────────────────────────────

st.subheader("Performance")
st.markdown("Five-fold cross-validation grouped by repository: no repository is in both "
            "training and test.")

perf = {
    "Language":  ["Python", "JavaScript", "C++", "Java"],
    "AUROC":     ["0.962", "0.946", "0.896", "0.886"],
    "Human F1":  ["90.7", "88.2", "82.1", "80.8"],
    "Agent F1":  ["90.7", "88.1", "81.6", "80.2"],
}
st.dataframe(pd.DataFrame(perf), width="stretch", hide_index=True)

st.markdown("""
**Age check.** Human code from repositories created July 2021 to October 2022, which
the detector never saw, tests whether it simply flags newer code. Share of human code
wrongly called agent-authored (score of 0.5 or more):
""")
age = {
    "Language": ["C++", "Java", "JavaScript", "Python"],
    "Human code before mid-2021 (cross-validation)": ["16.7%", "17.9%", "11.6%", "9.1%"],
    "Human code, repos created Jul 2021 to Oct 2022": ["16%", "17%", "11%", "17%"],
}
st.dataframe(pd.DataFrame(age), width="stretch", hide_index=True)
st.markdown("C++, Java and JavaScript show no age effect. Newer human Python is wrongly "
            "flagged about twice as often, which fits the move from Python 2 to Python 3 "
            "idioms (type hints, f-strings) that agents also use.")

st.divider()

# ── Limitations ───────────────────────────────────────────────────────────────

st.subheader("Limitations")
st.info(LIMITATIONS, icon="ℹ️")
st.markdown("""
- Agents' commits can include human edits, and human code can contain AI suggestions,
  so neither training label is guaranteed.
- Java functions are the weakest group (agent F1 77); most are only 5 to 7 lines long.
  Very short snippets get less reliable scores.
""")
