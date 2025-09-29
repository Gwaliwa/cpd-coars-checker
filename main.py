# This cell writes a reusable script `alignment_checker.py` to /mnt/data
# and, if the user's CSVs exist, runs it to produce outputs you can download.
#
# Usage (CLI):
#   python alignment_checker.py \
#       --cpd /path/to/consolidated_CPDs.csv \
#       --coar /path/to/final\ cosolidate.csv \
#       --text-col full_text \
#       --country-col country \
#       --region-col region \
#       --year-col year \
#       --mode latest \
#       --outdir /path/to/outdir
#
# Notes:
# - If your file has both CPDs and COARs together, pass it twice with filters: not supported in one go; provide two paths.
# - If topic probability columns exist (e.g., topic_Inclusion, topic_SEL, ...), the script will use them preferentially.
# - Otherwise, it will compute topic scores from keyword seeds and equivalents defined in TOPIC_SEEDS below.
# - Alignment categories:
#     Aligned
#     Partially aligned (related)
#     Gap: <CPD topic> not realized
#     Different priorities
#
# Outputs:
#   alignment_results.csv
#   alignment_summary_by_region.csv
#   alignment_summary_by_topic.csv

import os, re, sys, json, argparse, textwrap
from pathlib import Path
from typing import Dict, List, Tuple, Any
import pandas as pd
import numpy as np

SCRIPT_PATH = "/mnt/data/alignment_checker.py"

CODE = r'''
import os, re, sys, json, argparse
from pathlib import Path
from typing import Dict, List, Tuple, Any
import pandas as pd
import numpy as np

TOPIC_NAMES = ["Inclusion", "SEL", "Foundational", "Digital", "Green", "Pathways"]

# If your CSVs already include probability columns named like topic_Inclusion, topic_SEL, ...
# the script will prefer those. Otherwise it will compute scores from these seeds.
TOPIC_SEEDS: Dict[str, List[str]] = {
    "Inclusion": [
        r"\b(inclusion|inclusive education|leave no one behind|LNOB|disability inclusion|refugee|migrant|out[- ]of[- ]school)\b"
    ],
    "SEL": [
        r"\b(SEL|social and emotional learning|life skills|socio[- ]emotional|wellbeing|MHPSS|mental health|psychosocial)\b"
    ],
    "Foundational": [
        r"\b(foundation(al)? learning|literacy|numeracy|basic skills|remedial|catch[- ]up|early grade reading|EGRA|EGMA)\b"
    ],
    "Digital": [
        r"\b(digital (skills|literacy)|ICT|comput(er|ing)|coding|programming|online safety|media and information literacy|MIL|AI literacy|data literacy)\b"
    ],
    "Green": [
        r"\b(green skills|climate (education|resilience|adaptation|mitigation)|environment(al)? sustainability|DRR|disaster risk reduction)\b"
    ],
    "Pathways": [
        r"\b(pathways (to )?(work|employment)|employability|apprenticeship(s)?|internship(s)?|TVET|work[- ]based learning|transition to work)\b"
    ],
}

# Topics considered "related" for partial alignment scoring
RELATED = {
    ("Inclusion", "SEL"), ("SEL", "Inclusion"),
    ("SEL", "Foundational"), ("Foundational", "SEL"),
    ("Inclusion", "Foundational"), ("Foundational", "Inclusion"),
}

# If CPD is in one of these and COAR lands in the "core", we call it "not realized"
THIN_AREAS = {"Digital", "Green", "Pathways"}
CORE_AREAS = {"Inclusion", "SEL", "Foundational"}

def detect_columns(df: pd.DataFrame, candidates: List[str]) -> str:
    lowered = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    raise KeyError(f"Could not find any of the columns: {candidates} in {list(df.columns)[:10]}...")

def compile_regexes(seeds: Dict[str, List[str]]) -> Dict[str, List[re.Pattern]]:
    compiled: Dict[str, List[re.Pattern]] = {}
    for topic, patterns in seeds.items():
        compiled[topic] = [re.compile(pat, flags=re.IGNORECASE) for pat in patterns]
    return compiled

COMPILED = compile_regexes(TOPIC_SEEDS)

def score_text_topics(text: str) -> Dict[str, float]:
    if not isinstance(text, str) or not text.strip():
        return {k: 0.0 for k in TOPIC_NAMES}
    scores = {k: 0.0 for k in TOPIC_NAMES}
    for topic, regs in COMPILED.items():
        total = 0
        for rgx in regs:
            for _ in rgx.finditer(text):
                total += 1
        scores[topic] = float(total)
    total_sum = sum(scores.values())
    if total_sum > 0:
        # Normalize 0-1
        scores = {k: v / total_sum for k, v in scores.items()}
    return scores

def dominant_from_scores(row: pd.Series) -> Tuple[str, float]:
    # Row has topic_* columns
    vals = {t: float(row.get(f"topic_{t}", 0.0)) for t in TOPIC_NAMES}
    best_topic = max(vals, key=vals.get)
    best_score = vals[best_topic]
    return best_topic, best_score

def ensure_topic_scores(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    # If topic_* columns exist, keep; else compute from seeds
    have = [c for c in df.columns if c.startswith("topic_")]
    if set([f"topic_{t}" for t in TOPIC_NAMES]).issubset(set(have)):
        return df
    # compute
    topic_vectors = df[text_col].apply(score_text_topics)
    for t in TOPIC_NAMES:
        df[f"topic_{t}"] = topic_vectors.apply(lambda d: d.get(t, 0.0))
    return df

def summarize_dominant(df: pd.DataFrame, by: List[str]) -> pd.DataFrame:
    # Pick dominant topic per grouping by max avg score, then compute confidence as its share
    grouped = []
    for keys, sub in df.groupby(by):
        # average topic scores within the group
        means = {t: sub[f"topic_{t}"].mean() for t in TOPIC_NAMES}
        best = max(means, key=means.get)
        denom = sum(means.values()) or 1e-9
        conf = means[best] / denom
        rec = dict(zip(by, keys if isinstance(keys, tuple) else (keys,)))
        rec.update({"dominant_topic": best, "confidence": conf, **{f"mean_{t}": means[t] for t in TOPIC_NAMES}})
        grouped.append(rec)
    return pd.DataFrame(grouped)

def categorize_alignment(cpd_topic: str, coar_topic: str) -> str:
    if cpd_topic == coar_topic:
        return "Aligned"
    if (cpd_topic, coar_topic) in RELATED:
        return "Partially aligned (related)"
    if cpd_topic in THIN_AREAS and coar_topic in CORE_AREAS:
        return f"Gap: {cpd_topic} not realized"
    return "Different priorities"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpd", required=True, help="Path to CPDs CSV")
    ap.add_argument("--coar", required=True, help="Path to COARs CSV")
    ap.add_argument("--text-col", default="full_text", help="Text column name")
    ap.add_argument("--country-col", default="country", help="Country column name")
    ap.add_argument("--region-col", default="region", help="Region column name")
    ap.add_argument("--year-col", default="year", help="Year column name")
    ap.add_argument("--mode", choices=["latest", "aggregate"], default="latest",
                    help="How to pick COAR dominant topic per country: latest year vs average 2020–2024")
    ap.add_argument("--outdir", default=".", help="Output directory")
    args = ap.parse_args()

    cpd_df = pd.read_csv(args.cpd)
    coar_df = pd.read_csv(args.coar)

    # Detect/normalize column names
    c_country = args.country_col if args.country_col in cpd_df.columns else detect_columns(cpd_df, [args.country_col, "Country", "country_name", "on-country", "on_country"])
    c_region  = args.region_col  if args.region_col  in cpd_df.columns else detect_columns(cpd_df, [args.region_col, "Region", "unicef_region", "HQ Region", "hq_region"])
    c_year    = args.year_col    if args.year_col    in cpd_df.columns else detect_columns(cpd_df, [args.year_col, "Year", "year_start", "doc_year"])
    c_text    = args.text_col    if args.text_col    in cpd_df.columns else detect_columns(cpd_df, [args.text_col, "text", "fulltext", "Full_Text", "Full Text"])

    # Unify column names in both frames
    def rename_cols(df):
        mapping = {}
        for cand in [args.country_col, "Country", "country_name", "on-country", "on_country"]:
            if cand in df.columns: mapping[cand] = "country"
        for cand in [args.region_col, "Region", "unicef_region", "HQ Region", "hq_region"]:
            if cand in df.columns: mapping[cand] = "region"
        for cand in [args.year_col, "Year", "year_start", "doc_year"]:
            if cand in df.columns: mapping[cand] = "year"
        for cand in [args.text_col, "text", "fulltext", "Full_Text", "Full Text"]:
            if cand in df.columns: mapping[cand] = "full_text"
        return df.rename(columns=mapping)

    cpd_df = rename_cols(cpd_df)
    coar_df = rename_cols(coar_df)

    # Keep only needed columns
    for col in ["country", "region", "year", "full_text"]:
        if col not in cpd_df.columns:
            raise KeyError(f"CPD file is missing required column '{col}'. Found: {list(cpd_df.columns)[:12]}")
        if col not in coar_df.columns:
            raise KeyError(f"COAR file is missing required column '{col}'. Found: {list(coar_df.columns)[:12]}")

    # Clean/normalize
    def clean_country(x):
        if not isinstance(x, str):
            return x
        x = x.strip()
        # Remove region-like labels mistakenly in country
        x = re.sub(r"\b(HQ|Headquarters)\b", "", x, flags=re.I)
        return re.sub(r"\s+", " ", x)

    for df in (cpd_df, coar_df):
        df["country"] = df["country"].astype(str).map(clean_country)
        df["region"] = df["region"].astype(str).str.strip()
        # Ensure numeric year
        df["year"] = pd.to_numeric(df["year"], errors="coerce")

    # Ensure topic columns exist or compute
    cpd_df = ensure_topic_scores(cpd_df, "full_text")
    coar_df = ensure_topic_scores(coar_df, "full_text")

    # CPD: one dominant topic per country (aggregate across CPDs if multiple)
    cpd_dom = summarize_dominant(cpd_df, by=["country", "region"])
    cpd_dom = cpd_dom.rename(columns={"dominant_topic": "cpd_topic", "confidence": "cpd_confidence"})

    # COAR: per country pick latest or aggregate
    if args.mode == "latest":
        coar_df_nonnull = coar_df.dropna(subset=["year"])
        idx = coar_df_nonnull.groupby("country")["year"].idxmax()
        coar_latest = coar_df_nonnull.loc[idx].copy()
        coar_dom = summarize_dominant(coar_latest, by=["country", "region"])
    else:  # aggregate 2020-2024 average
        coar_dom = summarize_dominant(coar_df, by=["country", "region"])
    coar_dom = coar_dom.rename(columns={"dominant_topic": "coar_topic", "confidence": "coar_confidence"})

    # Merge CPD vs COAR by country (and prefer non-empty region from either side)
    merged = pd.merge(cpd_dom, coar_dom, on=["country"], how="outer", suffixes=("_cpd", "_coar"))
    def pick_region(row):
        for col in ["region_cpd", "region_coar"]:
            val = row.get(col)
            if isinstance(val, str) and val.strip():
                return val
        return row.get("region_cpd") or row.get("region_coar")
    merged["region"] = merged.apply(pick_region, axis=1)

    # Alignment label
    merged["alignment"] = merged.apply(lambda r: categorize_alignment(str(r.get("cpd_topic", "")), str(r.get("coar_topic", ""))), axis=1)

    # Tidy columns
    keep_cols = ["country", "region", "cpd_topic", "cpd_confidence", "coar_topic", "coar_confidence", "alignment"]
    # add topic mean columns if present
    for t in TOPIC_NAMES:
        ct = f"mean_{t}"
        if ct in merged.columns:
            keep_cols.append(ct)
    out_df = merged[keep_cols].sort_values(["region", "country"])

    # Summaries
    by_region = out_df.pivot_table(index="region", columns="alignment", values="country", aggfunc="nunique", fill_value=0).reset_index()
    by_topic = out_df.pivot_table(index="cpd_topic", columns="alignment", values="country", aggfunc="nunique", fill_value=0).reset_index()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(outdir / "alignment_results.csv", index=False)
    by_region.to_csv(outdir / "alignment_summary_by_region.csv", index=False)
    by_topic.to_csv(outdir / "alignment_summary_by_topic.csv", index=False)

    print(f"Wrote: {outdir/'alignment_results.csv'}")
    print(f"Wrote: {outdir/'alignment_summary_by_region.csv'}")
    print(f"Wrote: {outdir/'alignment_summary_by_topic.csv'}")

if __name__ == "__main__":
    main()
'''
# Write the script
with open(SCRIPT_PATH, "w", encoding="utf-8") as f:
    f.write(CODE)

# Try running it immediately if the hinted files exist
cpd_path = "/mnt/data/consolidated_CPDs.csv"
coar_path = "/mnt/data/final cosolidate.csv"  # as provided; keep the space if present
outputs = {}
if os.path.exists(cpd_path) and os.path.exists(coar_path):
    import subprocess, shlex
    outdir = "/mnt/data"
    cmd = f"python {shlex.quote(SCRIPT_PATH)} --cpd {shlex.quote(cpd_path)} --coar {shlex.quote(coar_path)} --outdir {shlex.quote(outdir)} --mode latest"
    try:
        completed = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=240)
        outputs["returncode"] = completed.returncode
        outputs["stdout"] = completed.stdout
        outputs["stderr"] = completed.stderr
    except Exception as e:
        outputs["error"] = str(e)

outputs, SCRIPT_PATH, os.path.exists("/mnt/data/alignment_results.csv"), os.path.exists("/mnt/data/alignment_summary_by_region.csv"), os.path.exists("/mnt/data/alignment_summary_by_topic.csv")
