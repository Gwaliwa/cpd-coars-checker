# app_alignment_streamlit.py
# CPD ↔ COAR Alignment Checker — robust + aliasing + multi-country + CPD-window + sentence evidence
# Run:
#   pip install -r requirements.txt
#   streamlit run app_alignment_streamlit.py --server.port 8502

import io, re, json, sys, unicodedata, difflib
from typing import Dict, List, Any, Tuple, Set, Optional
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st

# ============================== Branding (logo) ==============================
st.set_page_config(page_title="CPD ↔ COAR Alignment Checker — UNICEF", layout="wide")

def resource_path(name: str) -> Path:
    bases = [
        Path(getattr(sys, "_MEIPASS", "")) if hasattr(sys, "_MEIPASS") else None,
        Path(__file__).parent,
        Path.cwd(),
    ]
    for b in [x for x in bases if x]:
        p = b / name
        if p.exists():
            return p
    return Path(name)

def find_logo_bytes(filename: str = "unicef_logo.png") -> Optional[bytes]:
    p = resource_path(filename)
    try:
        return p.read_bytes() if p.exists() else None
    except Exception:
        return None

col_logo, col_title = st.columns([1, 5])
with col_logo:
    _logo = find_logo_bytes("unicef_logo.png")
    if _logo:
        st.image(_logo, use_container_width=True)
    else:
        st.caption(" ")
with col_title:
    st.title("CPD ↔ COAR Alignment Checker")
    st.caption("UNICEF — Evaluation • Data • Education")

# =========================== Defaults & special keys =========================
DEFAULT_SEEDS: Dict[str, List[str]] = {
    "Inclusion": [r"\b(inclusion|inclusive education|leave no one behind|LNOB|disability inclusion|refugee|migrant|out[- ]of[- ]school)\b"],
    "SEL": [r"\b(SEL|social and emotional learning|life skills|socio[- ]emotional|wellbeing|MHPSS|mental health|psychosocial)\b"],
    "Foundational": [r"\b(foundation(al)? learning|literacy|numeracy|basic skills|remedial|catch[- ]up|early grade reading|EGRA|EGMA)\b"],
    "Digital": [r"\b(digital (skills|literacy)|ICT|comput(er|ing)|coding|programming|online safety|media and information literacy|MIL|AI literacy|data literacy)\b"],
    "Green": [r"\b(green skills|climate (education|resilience|adaptation|mitigation)|environment(al)? sustainability|DRR|disaster risk reduction)\b"],
    "Pathways": [r"\b(pathways (to )?(work|employment)|employability|apprenticeship(s)?|internship(s)?|TVET|work[- ]based learning|transition to work)\b"],
}
DEFAULT_RELATED = [["Inclusion","SEL"], ["SEL","Foundational"], ["Inclusion","Foundational"]]

SPECIAL_KEYS: Set[str] = {
    "related_pairs", "core_topics", "thin_topics",
    "core_threshold", "gap_rules", "family_map",
    "core_source", "core_source_weights",
    # performance helpers (no UI change)
    "perf_mode", "truncate_chars", "match_mode", "disable_summaries", "prune_columns",
    # country harmonization + windowing
    "country_aliases", "auto_alias", "auto_alias_threshold",
    "coar_year_window", "coar_year_filter",
    # evidence
    "collect_evidence", "evidence_for", "evidence_window",
    "evidence_window_words", "evidence_max_snippets",
    "evidence_topics", "evidence_max_coar_rows"
}

# ============================= Lightweight controls ==========================
PERF_DEFAULTS = {
    "perf_mode": "standard",
    "truncate_chars": None,
    "match_mode": "frequency",
    "disable_summaries": False,
    "prune_columns": True
}

def perf_get(seeds_json):
    def _get(k, default):
        return seeds_json.get(k, default) if isinstance(seeds_json, dict) else default
    cfg = {k: _get(k, v) for k, v in PERF_DEFAULTS.items()}
    cfg["perf_mode"] = str(cfg["perf_mode"]).lower() if cfg["perf_mode"] else "standard"
    if cfg["perf_mode"] not in {"light","standard"}:
        cfg["perf_mode"] = "standard"
    try:
        raw = _get("truncate_chars", None)
        cfg["truncate_chars"] = None if raw in (None, "", 0) else max(1000, int(raw))
    except Exception:
        cfg["truncate_chars"] = None
    mm = str(cfg["match_mode"]).lower() if cfg["match_mode"] else "frequency"
    cfg["match_mode"] = mm if mm in {"presence","frequency"} else "frequency"
    cfg["disable_summaries"] = bool(cfg["disable_summaries"])
    cfg["prune_columns"] = bool(cfg["prune_columns"])
    return cfg

def _maybe_truncate(text: str, limit: Optional[int]) -> str:
    if limit is None or not isinstance(text, str): return text
    if len(text) <= limit: return text
    half = limit // 2
    return text[:half] + " ... " + text[-half:]

# =============================== Helper utils ===============================
def _decode_bytes(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except Exception:
        return raw.decode("latin-1", errors="ignore")

def read_uploaded(file) -> Tuple[pd.DataFrame, str, List[str]]:
    notes: List[str] = []
    name = getattr(file, "name", "")
    ext = name.lower().split(".")[-1] if "." in name else ""
    raw = file.getvalue()
    if ext == "csv" or not ext:
        for attempt in [
            dict(engine="c", on_bad_lines="skip"),
            dict(engine="python", sep=None, on_bad_lines="skip")
        ]:
            try:
                return pd.read_csv(io.BytesIO(raw), **attempt), "csv", notes
            except Exception as e:
                notes.append(f"CSV parse retry with {attempt.get('engine')} engine: {str(e).splitlines()[0]}")
        ext = "txt"
    if ext == "txt":
        text = _decode_bytes(raw)
        df = pd.DataFrame([{"country": Path(name).stem or "TXT_Doc",
                            "region": "",
                            "year": np.nan,
                            "full_text": text}])
        return df, "txt", notes
    try:
        df = pd.read_csv(io.BytesIO(raw), engine="python", sep=None, on_bad_lines="skip")
        return df, "csv", notes
    except Exception:
        text = _decode_bytes(raw)
        df = pd.DataFrame([{"country": "TXT_Doc", "region": "", "year": np.nan, "full_text": text}])
        return df, "txt", notes

def peek_columns(file) -> List[str]:
    if not file:
        return []
    raw = file.getvalue()
    name = getattr(file, "name", "")
    ext = name.lower().split(".")[-1] if "." in name else ""
    if ext == "csv" or not ext:
        try:
            return list(pd.read_csv(io.BytesIO(raw), nrows=0).columns)
        except Exception:
            return ["full_text", "country", "region", "year"]
    return ["full_text", "country", "region", "year"]

def best_guess_text_col(cols: List[str]) -> str:
    if not cols: return "full_text"
    lowered = {c.lower(): c for c in cols}
    for cand in ["full_text","fulltext","text","body_text","content","document","Full Text","Full_Text"]:
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    return cols[0]

def normalize_cols(df: pd.DataFrame, country_col: str, region_col: str, year_col: str, text_col: str) -> pd.DataFrame:
    mapping: Dict[str, str] = {}
    for cand in [country_col, "Country", "country_name", "on-country", "on_country"]:
        if cand in df.columns: mapping[cand] = "country"
    for cand in [region_col, "Region", "unicef_region", "HQ Region", "hq_region"]:
        if cand in df.columns: mapping[cand] = "region"
    for cand in [year_col, "Year", "year_start", "doc_year"]:
        if cand in df.columns: mapping[cand] = "year"
    for cand in [text_col, "text", "fulltext", "Full_Text", "Full Text", "full_text", "body_text", "content", "document"]:
        if cand in df.columns: mapping[cand] = "full_text"
    df = df.rename(columns=mapping).copy()

    def clean_country(x):
        if not isinstance(x, str): return x
        x = x.strip()
        x = re.sub(r"\b(HQ|Headquarters)\b", "", x, flags=re.I)
        return re.sub(r"\s+", " ", x)
    if "country" in df.columns:
        df["country"] = df["country"].astype(str, errors="ignore").map(clean_country)
    if "region" in df.columns:
        df["region"] = df["region"].astype(str, errors="ignore").str.strip()
    if "year" in df.columns:
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
    return df

# ================= JSON handling: tolerant seeds/controls parsing ============
def _strip_trailing_commas(text: str) -> str:
    return re.sub(r",(\s*[\]}])", r"\1", text)

def safe_json_loads(text: str, fallback: Any) -> Tuple[Any, List[str]]:
    notes: List[str] = []
    if not isinstance(text, str) or not text.strip():
        return fallback, ["Seeds editor empty; using defaults."]
    try:
        return json.loads(text), notes
    except Exception:
        notes.append("Seeds JSON invalid; attempting auto-fix.")
        t2 = _strip_trailing_commas(text).replace("'", '"')
        try:
            return json.loads(t2), notes
        except Exception:
            kws = re.split(r"[;,]\s*", text.strip())
            kws = [k for k in kws if k]
            if kws:
                patt = "|".join(re.escape(k) for k in kws)
                obj = {"General": [rf"\b({patt})\b"]}
                notes.append("Seeds JSON not parseable; treated as keyword list under 'General'.")
                return obj, notes
            notes.append("Failed to parse seeds JSON; using defaults.")
            return fallback, notes

def normalize_topic_seeds(obj: Any) -> Tuple[Dict[str, List[str]], List[str]]:
    notes: List[str] = []
    if isinstance(obj, dict):
        out: Dict[str, List[str]] = {}
        for k, v in obj.items():
            if k in SPECIAL_KEYS or v is None:
                continue
            if isinstance(v, str):
                parts = [p.strip() for p in re.split(r"[;,\n]", v) if p.strip()]
                if parts and all(re.fullmatch(r"[A-Za-z0-9 _\-]+", p) for p in parts):
                    patt = "|".join(re.escape(p) for p in parts)
                    out[str(k)] = [rf"\b({patt})\b"]
                else:
                    out[str(k)] = [v]
            elif isinstance(v, list):
                cleaned = []
                for item in v:
                    if not isinstance(item, str) or not item.strip():
                        continue
                    s = item.strip()
                    if not re.search(r"[\\\[\]\(\)\|\?\+\*\.\^\$\{\}]", s):
                        s = rf"\b({re.escape(s)})\b"
                    cleaned.append(s)
                if cleaned:
                    out[str(k)] = cleaned
        if out:
            return out, notes
        return DEFAULT_SEEDS, ["No valid topics found; using defaults."]
    elif isinstance(obj, list):
        names = [str(x).strip() for x in obj if str(x).strip()]
        if names:
            patt = "|".join(re.escape(n) for n in names)
            return {"General": [rf"\b({patt})\b"]}, notes
    return DEFAULT_SEEDS, ["Seeds not in expected structure; using defaults."]

# ================= Country normalization, aliasing, and suggestions ==========
DEFAULT_COUNTRY_ALIASES = {
    "cote d ivoire": "Côte d’Ivoire",
    "cote d'ivoire": "Côte d’Ivoire",
    "cote de voire": "Côte d’Ivoire",
    "cote d voire": "Côte d’Ivoire",
    "corte de voire": "Côte d’Ivoire",
    "ivory coast": "Côte d’Ivoire",
    "state of palestine": "State of Palestine",
    "palestine": "State of Palestine",
    "lao pdr": "Lao People’s Democratic Republic",
    "lao people's democratic republic": "Lao People’s Democratic Republic",
    "viet nam": "Viet Nam",
    "vietnam": "Viet Nam",
    "syrian arab republic": "Syrian Arab Republic",
    "syria": "Syrian Arab Republic",
    "türkiye": "Türkiye",
    "turkiye": "Türkiye",
    "turkey": "Türkiye",
    "eswatini": "Eswatini",
    "swaziland": "Eswatini",
    "cabo verde": "Cabo Verde",
    "cape verde": "Cabo Verde",
    "timor-leste": "Timor-Leste",
    "east timor": "Timor-Leste",
    "russian federation": "Russian Federation",
    "russia": "Russian Federation",
    "kyrgyz republic": "Kyrgyzstan",
}

def _norm_country_key(name: str) -> str:
    if not isinstance(name, str):
        name = "" if pd.isna(name) else str(name)
    s = name.strip().lower()
    s = s.replace("&", " and ")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^\w\s-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def build_alias_map(user_aliases: dict | None) -> dict:
    user_aliases = user_aliases or {}
    m = { _norm_country_key(k): v for k, v in DEFAULT_COUNTRY_ALIASES.items() }
    m.update({ _norm_country_key(k): v for k, v in user_aliases.items() })
    return m

def apply_aliases(df: pd.DataFrame, col: str, alias_map: dict) -> pd.DataFrame:
    if col not in df.columns or not alias_map:
        return df
    df = df.copy()
    def _map(v):
        key = _norm_country_key(v)
        return alias_map.get(key, v)
    df[col] = df[col].apply(_map)
    return df

def suggest_aliases(left_names: list[str], right_names: list[str], cutoff: float = 0.95):
    left_norm  = {n: _norm_country_key(n) for n in left_names}
    right_norm = {n: _norm_country_key(n) for n in right_names}
    right_by_norm = {}
    for orig, nk in right_norm.items():
        right_by_norm.setdefault(nk, orig)
    suggestions = []
    left_only = [orig for orig in left_names if _norm_country_key(orig) not in right_by_norm]
    right_norm_keys = list(right_norm.values())
    for orig in left_only:
        nk = _norm_country_key(orig)
        if not nk: continue
        best = difflib.get_close_matches(nk, right_norm_keys, n=1, cutoff=cutoff)
        if best:
            best_norm = best[0]
            score = difflib.SequenceMatcher(None, nk, best_norm).ratio()
            suggestions.append((orig, right_by_norm[best_norm], round(score, 3)))
    return suggestions

# ==================== Multi-country COAR and CPD-window filter ==============
def split_multi_countries(name: str) -> list[str]:
    if not isinstance(name, str):
        return []
    parts = re.split(r"\s*[;/|]\s*", name.strip())
    parts = [p for p in (x.strip() for x in parts) if p]
    return parts or [name.strip()]

def filter_coar_by_cpd_window(coar_df, cpd_df, window_years: int|None, explicit: dict|None):
    if not isinstance(coar_df, pd.DataFrame) or "year" not in coar_df.columns:
        return coar_df
    if isinstance(explicit, dict):
        start = explicit.get("start", None); end = explicit.get("end", None)
        if start is not None: coar_df = coar_df[coar_df["year"] >= float(start)]
        if end   is not None: coar_df = coar_df[coar_df["year"] <= float(end)]
        return coar_df
    if not window_years or window_years <= 0:
        return coar_df
    if "country" not in cpd_df.columns or "year" not in cpd_df.columns:
        return coar_df
    latest_cpd_year = (cpd_df.dropna(subset=["year"])
                             .groupby("country", dropna=False)["year"].max())
    def keep_row(r):
        cy = latest_cpd_year.get(r["country"], np.nan)
        if pd.isna(cy):
            return True
        start = float(cy) - (window_years - 1)
        return (r["year"] >= start) and (r["year"] <= float(cy))
    return coar_df[coar_df.apply(keep_row, axis=1)]

# ========================= Topic scoring & dominance =========================
@st.cache_data(show_spinner=False)
def compile_seeds(seeds: Dict[str, List[str]]) -> Dict[str, List[re.Pattern]]:
    compiled: Dict[str, List[re.Pattern]] = {}
    for topic, pats in seeds.items():
        regs: List[re.Pattern] = []
        for p in pats:
            try:
                regs.append(re.compile(p, flags=re.IGNORECASE))
            except Exception:
                try:
                    regs.append(re.compile(re.escape(p), flags=re.IGNORECASE))
                except Exception:
                    pass
        compiled[topic] = regs or [re.compile(r"$^")]
    return compiled

def ensure_topic_scores(df: pd.DataFrame, text_col: str,
                        compiled: Dict[str, List[re.Pattern]],
                        topic_names: List[str],
                        match_mode: str = "frequency",
                        truncate_chars: Optional[int] = None) -> pd.DataFrame:
    have = [c for c in df.columns if c.startswith("topic_")]
    want = [f"topic_{t}" for t in topic_names]
    if set(want).issubset(have):
        return df
    def score_row(text: Any) -> Dict[str, float]:
        if not isinstance(text, str) or not text.strip():
            return {k: 0.0 for k in topic_names}
        t = _maybe_truncate(text, truncate_chars)
        if match_mode == "presence":
            scores = {}
            for topic, regs in compiled.items():
                hit = 0.0
                for rgx in regs:
                    try:
                        if rgx.search(t):
                            hit = 1.0
                            break
                    except Exception:
                        continue
                scores[topic] = hit
            return scores
        scores = {k: 0.0 for k in topic_names}
        for topic, regs in compiled.items():
            total = 0
            for rgx in regs:
                try:
                    total += len(list(rgx.finditer(t)))
                except Exception:
                    continue
            scores[topic] = float(total)
        s = sum(scores.values())
        if s > 0:
            scores = {k: v/s for k, v in scores.items()}
        return scores
    topic_vecs = df[text_col].apply(score_row)
    for t in topic_names:
        df[f"topic_{t}"] = topic_vecs.apply(lambda d: d.get(t, 0.0))
    return df

def summarize_dominant(df: pd.DataFrame, by: List[str], topic_names: List[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if df is None or df.empty:
        return pd.DataFrame()
    for keys, sub in df.groupby(by, dropna=False):
        means = {t: sub.get(f"topic_{t}", pd.Series([0.0])).mean() for t in topic_names}
        best = max(means, key=means.get)
        denom = sum(means.values()) or 1e-9
        conf = means[best] / denom
        rec = dict(zip(by, keys if isinstance(keys, tuple) else (keys,)))
        rec.update({"dominant_topic": best, "confidence": conf,
                    **{f"mean_{t}": float(means[t]) for t in topic_names}})
        rows.append(rec)
    return pd.DataFrame(rows)

def pick_latest_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty or "year" not in df.columns:
        return df if df is not None else pd.DataFrame()
    df_nonnull = df.dropna(subset=["year"])
    if df_nonnull.empty:
        return df_nonnull
    idx = df_nonnull.groupby("country", dropna=False)["year"].idxmax()
    return df_nonnull.loc[idx].copy()

# ========================= CORE/THIN auto + overrides ========================
def topic_shares(dom_df: pd.DataFrame, topic_names: List[str]) -> Dict[str, float]:
    if dom_df is None or dom_df.empty or "dominant_topic" not in dom_df.columns:
        return {t: 0.0 for t in topic_names}
    total = max(1, dom_df["country"].nunique(dropna=False))
    counts = dom_df["dominant_topic"].value_counts(dropna=True).to_dict()
    return {t: counts.get(t, 0) / total for t in topic_names}

def pick_core_thin_from_shares(shares: Dict[str, float], threshold: float) -> Tuple[Set[str], Set[str]]:
    core = {t for t, s in shares.items() if s >= threshold}
    if not core:
        tops = sorted(shares.items(), key=lambda kv: kv[1], reverse=True)[:3]
        core = {t for t, _ in tops}
    thin = set(shares.keys()) - core
    return core, thin

def choose_core_thin(cpd_dom: pd.DataFrame,
                     coar_dom: pd.DataFrame,
                     topic_names: List[str],
                     source: str = "COAR",
                     weights: Optional[Dict[str, float]] = None,
                     threshold: float = 0.15) -> Tuple[Set[str], Set[str]]:
    s_cpd  = topic_shares(cpd_dom,  topic_names)
    s_coar = topic_shares(coar_dom, topic_names)
    src = (source or "COAR").upper()
    if src == "CPD":
        shares = s_cpd
    elif src == "BOTH":
        w_cpd  = float((weights or {}).get("CPD", 0.5))
        w_coar = float((weights or {}).get("COAR", 0.5))
        z = max(1e-9, w_cpd + w_coar)
        shares = {t: (w_cpd * s_cpd[t] + w_coar * s_coar[t]) / z for t in topic_names}
    else:
        shares = s_coar
    return pick_core_thin_from_shares(shares, threshold)

# =========================== Related / gap logic =============================
def normalize_related(pairs: Any, topic_names: List[str], notes: List[str]) -> Set[frozenset]:
    rel: Set[frozenset] = set()
    if not isinstance(pairs, list):
        return rel
    for p in pairs:
        if isinstance(p, (list, tuple)) and len(p) == 2:
            a, b = str(p[0]), str(p[1])
            if a in topic_names and b in topic_names and a != b:
                rel.add(frozenset((a, b)))
            else:
                notes.append(f"Ignored related pair [{a}, {b}] (unknown or duplicate).")
        else:
            notes.append("Ignored a malformed related pair (must be a list of two items).")
    return rel

def is_related(a: str, b: str, related_sym: Set[frozenset]) -> bool:
    return frozenset((a, b)) in related_sym

def to_set_name(name: str, CORE_SET: Set[str], THIN_SET: Set[str]) -> Set[str]:
    if name == "CORE": return CORE_SET
    if name == "THIN": return THIN_SET
    return set()

def match_gap_rule(rule: Dict[str, Any], cpd: str, coar: str,
                   CORE_SET: Set[str], THIN_SET: Set[str]) -> bool:
    try:
        if "if_cpd" in rule and cpd != rule["if_cpd"]: return False
        if "if_cpd_in" in rule and cpd not in set(rule["if_cpd_in"]): return False
        if "if_cpd_in_set" in rule and cpd not in to_set_name(rule["if_cpd_in_set"], CORE_SET, THIN_SET): return False
        if "and_coar" in rule and coar != rule["and_coar"]: return False
        if "and_coar_in" in rule and coar not in set(rule["and_coar_in"]): return False
        if "and_coar_in_set" in rule and coar not in to_set_name(rule["and_coar_in_set"], CORE_SET, THIN_SET): return False
        return True
    except Exception:
        return False

def apply_gap_rules(gap_rules: Any, cpd: str, coar: str,
                    CORE_SET: Set[str], THIN_SET: Set[str]) -> Optional[str]:
    if not isinstance(gap_rules, list):
        return None
    for rule in gap_rules:
        if isinstance(rule, dict) and match_gap_rule(rule, cpd, coar, CORE_SET, THIN_SET):
            try:
                return rule.get("label", "Gap").format(cpd=cpd, coar=coar)
            except Exception:
                return rule.get("label", "Gap")
    return None

def _missing(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and np.isnan(v):
        return True
    s = str(v).strip()
    return s == "" or s.lower() == "nan"

def categorize_alignment(cpd_key: str, coar_key: str,
                         core_set: Set[str], thin_set: Set[str],
                         related_sym: Set[frozenset],
                         gap_rules: Optional[List[Dict[str, Any]]] = None,
                         family_map: Optional[Dict[str, str]] = None) -> str:
    if _missing(cpd_key) and _missing(coar_key):
        return "Insufficient data (no CPD & COAR text)"
    if _missing(cpd_key):
        return "Insufficient CPD data"
    if _missing(coar_key):
        return "Insufficient COAR data"
    if cpd_key == coar_key:
        return "Aligned"
    if is_related(cpd_key, coar_key, related_sym):
        return "Partially aligned (related)"
    gap_label = apply_gap_rules(gap_rules or [], cpd_key, coar_key, core_set, thin_set)
    if gap_label:
        return gap_label
    if cpd_key in thin_set and coar_key in core_set:
        return f"Gap: {cpd_key} not realized"
    if isinstance(family_map, dict):
        fam_cpd = family_map.get(cpd_key)
        fam_coar = family_map.get(coar_key)
        if fam_cpd and fam_coar and fam_cpd != fam_coar:
            return f"Different priorities ({fam_cpd} → {fam_coar})"
    return "Different priorities"

# ============================ Evidence (sentence snippets) ===================
EVIDENCE_DEFAULTS = {
    "collect_evidence": True,         # enabled by default (audit)
    "evidence_for": "both",           # "cpd" | "coar" | "both"
    "evidence_window": "sentence",    # "sentence" | "words"
    "evidence_window_words": 20,      # used if window == "words"
    "evidence_max_snippets": 2,       # per (country,source,topic)
    "evidence_topics": [],            # [] => use row’s CPD+COAR dominant topics
    "evidence_max_coar_rows": 1       # when aggregate, cap COAR rows per country
}

def ev_get(seeds_json):
    def _get(k, d): return seeds_json.get(k, d) if isinstance(seeds_json, dict) else d
    cfg = {k: _get(k, v) for k, v in EVIDENCE_DEFAULTS.items()}
    cfg["collect_evidence"] = bool(cfg["collect_evidence"])
    w = str(cfg.get("evidence_window", "sentence")).lower()
    cfg["evidence_window"] = w if w in {"sentence","words"} else "sentence"
    x = str(cfg.get("evidence_for","both")).lower()
    cfg["evidence_for"] = x if x in {"cpd","coar","both"} else "both"
    try: cfg["evidence_window_words"] = max(5, int(cfg["evidence_window_words"]))
    except: cfg["evidence_window_words"] = 20
    try: cfg["evidence_max_snippets"] = max(1, int(cfg["evidence_max_snippets"]))
    except: cfg["evidence_max_snippets"] = 2
    try: cfg["evidence_max_coar_rows"] = max(1, int(cfg["evidence_max_coar_rows"]))
    except: cfg["evidence_max_coar_rows"] = 1
    topics = _get("evidence_topics", [])
    cfg["evidence_topics"] = [t for t in topics if isinstance(t, str)]
    return cfg

SENT_SPLIT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9])')

def split_sentences(text: str) -> List[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    parts = [s.strip() for s in SENT_SPLIT_RE.split(text.strip()) if s.strip()]
    return parts or [text.strip()]

def find_snippets(text: str, patterns: List[re.Pattern],
                  window: str = "sentence", window_words: int = 20,
                  max_snippets: int = 2) -> List[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    out, seen = [], set()
    if window == "sentence":
        for sent in split_sentences(text):
            try:
                if any(p.search(sent) for p in patterns):
                    s = sent.strip()
                    if s and s not in seen:
                        out.append(s); seen.add(s)
                        if len(out) >= max_snippets: break
            except Exception:
                continue
        return out
    # word window
    tokens = text.split()
    spans = []
    for p in patterns:
        for m in p.finditer(text):
            spans.append((m.start(), m.end()))
    spans.sort()
    for start, end in spans:
        left_i  = max(0, len(text[:start].split()) - window_words)
        right_i = min(len(tokens), len(text[:end].split()) + window_words)
        snippet = " ".join(tokens[left_i:right_i]).strip()
        if snippet and snippet not in seen:
            out.append(snippet); seen.add(snippet)
            if len(out) >= max_snippets: break
    return out

def collect_evidence(cpd_df: pd.DataFrame, coar_df: pd.DataFrame,
                     merged: pd.DataFrame, compiled: Dict[str, List[re.Pattern]],
                     topic_names: List[str], cfg: Dict[str, Any],
                     mode: str, truncate_chars: Optional[int]) -> pd.DataFrame:
    rows = []
    topics_filter = set(cfg["evidence_topics"]) if cfg["evidence_topics"] else None

    def pats_for(topic: str) -> List[re.Pattern]:
        return compiled.get(topic, [])

    cpd_by_cty = {c: g for c, g in cpd_df.groupby("country", dropna=False)} if isinstance(cpd_df, pd.DataFrame) else {}
    coar_by_cty = {c: g for c, g in coar_df.groupby("country", dropna=False)} if isinstance(coar_df, pd.DataFrame) else {}

    for _, r in merged.iterrows():
        country = r.get("country")
        if not isinstance(country, str) or not country.strip():
            continue

        if topics_filter:
            wanted = {t for t in topics_filter if t in topic_names}
        else:
            wanted = set()
            if not _missing(r.get("cpd_topic")):  wanted.add(str(r.get("cpd_topic")))
            if not _missing(r.get("coar_topic")): wanted.add(str(r.get("coar_topic")))

        # CPD side
        if cfg["evidence_for"] in {"cpd","both"} and country in cpd_by_cty:
            sub = cpd_by_cty[country]
            for topic in wanted:
                pats = pats_for(topic)
                if not pats: continue
                snippets = []
                for _, row in sub.iterrows():
                    text = _maybe_truncate(row.get("full_text",""), truncate_chars)
                    ss = find_snippets(text, pats,
                                       window=cfg["evidence_window"],
                                       window_words=cfg["evidence_window_words"],
                                       max_snippets=cfg["evidence_max_snippets"])
                    for s in ss:
                        snippets.append((row.get("year", np.nan), s))
                    if len(snippets) >= cfg["evidence_max_snippets"]:
                        break
                for y, s in snippets[:cfg["evidence_max_snippets"]]:
                    rows.append({"country": country, "source": "CPD", "year": y, "topic": topic, "snippet": s})

        # COAR side
        if cfg["evidence_for"] in {"coar","both"} and country in coar_by_cty:
            sub = coar_by_cty[country]
            if mode == "latest" and "year" in sub.columns:
                y = sub["year"].dropna().max()
                sub = sub[sub["year"] == y]
            else:
                sub = sub.head(cfg["evidence_max_coar_rows"])
            for topic in wanted:
                pats = pats_for(topic)
                if not pats: continue
                snippets = []
                for _, row in sub.iterrows():
                    text = _maybe_truncate(row.get("full_text",""), truncate_chars)
                    ss = find_snippets(text, pats,
                                       window=cfg["evidence_window"],
                                       window_words=cfg["evidence_window_words"],
                                       max_snippets=cfg["evidence_max_snippets"])
                    for s in ss:
                        snippets.append((row.get("year", np.nan), s))
                    if len(snippets) >= cfg["evidence_max_snippets"]:
                        break
                for y, s in snippets[:cfg["evidence_max_snippets"]]:
                    rows.append({"country": country, "source": "COAR", "year": y, "topic": topic, "snippet": s})

    return pd.DataFrame(rows)

# ================================== UI ======================================
with st.expander("1) Upload CSVs", expanded=True):
    cpd_file = st.file_uploader("CPD file (.csv or .txt)", type=["csv","txt"], key="cpd_csv")
    coar_file = st.file_uploader("COAR file (.csv or .txt)", type=["csv","txt"], key="coar_csv")

cpd_cols = peek_columns(cpd_file) if cpd_file else []
coar_cols = peek_columns(coar_file) if coar_file else []

with st.expander("2) Column mapping", expanded=True):
    colA, colB, colC = st.columns(3)
    country_col = colA.text_input("Country column name (both files)", value="country")
    region_col  = colB.text_input("Region column name (both files)", value="region")
    year_col    = colC.text_input("Year column name (both files)", value="year")

    colD, colE = st.columns(2)
    if cpd_cols:
        default_cpd_text = best_guess_text_col(cpd_cols)
        cpd_text_col = colD.selectbox("CPD text column name", options=cpd_cols,
                                      index=cpd_cols.index(default_cpd_text) if default_cpd_text in cpd_cols else 0)
    else:
        cpd_text_col = colD.text_input("CPD text column name", value="full_text")
    if coar_cols:
        default_coar_text = best_guess_text_col(coar_cols)
        coar_text_col = colE.selectbox("COAR text column name", options=coar_cols,
                                       index=coar_cols.index(default_coar_text) if default_coar_text in coar_cols else 0)
    else:
        coar_text_col = colE.text_input("COAR text column name", value="full_text")

with st.expander("3) Options", expanded=True):
    mode = st.selectbox("COAR dominance mode", options=["latest", "aggregate"], index=0,
                        help="latest = pick most recent COAR per country; aggregate = average across years")
    allow_seed_edit = st.checkbox("Edit topic seeds & related pairs (JSON)", value=False)
    if allow_seed_edit:
        seeds_text = st.text_area(
            "Topic seeds (regex JSON; keys = topic names). Optional: core_topics, thin_topics, core_threshold (0–1), related_pairs, gap_rules, family_map, core_source ('COAR'|'CPD'|'BOTH'), core_source_weights, perf_mode ('light'|'standard'), truncate_chars, match_mode ('presence'|'frequency'), disable_summaries, prune_columns, country_aliases, auto_alias, auto_alias_threshold, coar_year_window, coar_year_filter, collect_evidence, evidence_*.",
            value=json.dumps(DEFAULT_SEEDS, indent=2), height=280
        )
        seeds_json, seeds_notes = safe_json_loads(seeds_text, DEFAULT_SEEDS)
        related_text = st.text_area("Related topic pairs (JSON list of 2-item lists)",
                                    value=json.dumps(DEFAULT_RELATED, indent=2), height=140)
        try:
            related_pairs_input = json.loads(related_text)
            related_notes: List[str] = []
        except Exception:
            related_pairs_input = DEFAULT_RELATED
            related_notes = ["Related pairs JSON invalid; using defaults."]
    else:
        seeds_json, seeds_notes = DEFAULT_SEEDS, []
        related_pairs_input, related_notes = DEFAULT_RELATED, []

run = st.button("Run alignment")

# ================================ Pipeline ==================================
if run:
    notes_global: List[str] = []
    if not cpd_file or not coar_file:
        st.error("Please upload both CPD and COAR files.")
        st.stop()

    cpd_df_raw, cpd_ext, cpd_notes = read_uploaded(cpd_file)
    coar_df_raw, coar_ext, coar_notes = read_uploaded(coar_file)
    notes_global += cpd_notes + coar_notes + seeds_notes + related_notes

    def _get(obj, key, default):
        return obj.get(key, default) if isinstance(obj, dict) else default

    perf = perf_get(seeds_json)
    ev_cfg = ev_get(seeds_json)  # evidence config

    topic_seeds, topic_notes = normalize_topic_seeds(seeds_json)
    topic_names = list(dict.fromkeys(topic_seeds.keys()))
    if not topic_names:
        st.error("No topics found after parsing seeds. Please provide at least one topic.")
        st.stop()
    notes_global += topic_notes

    related_from_editor = related_pairs_input or []
    related_from_inline = seeds_json.get("related_pairs", []) if isinstance(seeds_json, dict) else []
    related_sym = normalize_related(related_from_editor, topic_names, notes_global) | \
                  normalize_related(related_from_inline, topic_names, notes_global)

    core_threshold = _get(seeds_json, "core_threshold", 0.15)
    try:
        core_threshold = float(core_threshold)
    except Exception:
        notes_global.append("core_threshold not a number; using 0.15.")
        core_threshold = 0.15
    core_threshold = min(max(core_threshold, 0.0), 1.0)

    core_source = str(_get(seeds_json, "core_source", "COAR")).upper()
    if core_source not in {"COAR","CPD","BOTH"}:
        notes_global.append("core_source must be 'COAR','CPD', or 'BOTH'; defaulting to COAR.")
        core_source = "COAR"
    core_source_weights = _get(seeds_json, "core_source_weights", {})

    core_override = set(_get(seeds_json, "core_topics", []))
    thin_override = set(_get(seeds_json, "thin_topics", []))
    core_override = {t for t in core_override if t in topic_names}
    thin_override = {t for t in thin_override if t in topic_names}
    overlap = core_override & thin_override
    if overlap:
        thin_override -= overlap
        notes_global.append(f"Removed {sorted(overlap)} from thin_topics (also in core_topics).")

    gap_rules = _get(seeds_json, "gap_rules", [])
    family_map = _get(seeds_json, "family_map", {})

    # Normalize columns
    cpd_df  = normalize_cols(cpd_df_raw,  country_col, region_col, year_col, cpd_text_col)
    coar_df = normalize_cols(coar_df_raw, country_col, region_col, year_col, coar_text_col)

    # Country aliases & optional auto-alias suggestions/apply
    user_aliases = seeds_json.get("country_aliases", {}) if isinstance(seeds_json, dict) else {}
    alias_map = build_alias_map(user_aliases)
    cpd_df  = apply_aliases(cpd_df,  "country", alias_map)
    coar_df = apply_aliases(coar_df, "country", alias_map)

    auto_alias = bool(seeds_json.get("auto_alias", False)) if isinstance(seeds_json, dict) else False
    try:
        auto_thresh = float(seeds_json.get("auto_alias_threshold", 0.95)) if isinstance(seeds_json, dict) else 0.95
        auto_thresh = min(max(auto_thresh, 0.80), 0.99)
    except Exception:
        auto_thresh = 0.95

    cpd_countries_orig  = sorted(set(cpd_df["country"].dropna().astype(str)))
    coar_countries_orig = sorted(set(coar_df["country"].dropna().astype(str)))
    sug_cpd_to_coar  = suggest_aliases(cpd_countries_orig, coar_countries_orig, cutoff=auto_thresh)
    sug_coar_to_cpd  = suggest_aliases(coar_countries_orig, cpd_countries_orig, cutoff=auto_thresh)
    if auto_alias:
        tmp_map = { _norm_country_key(src): dst for src, dst, _ in (sug_cpd_to_coar + sug_coar_to_cpd) }
        if tmp_map:
            cpd_df  = apply_aliases(cpd_df,  "country", tmp_map)
            coar_df = apply_aliases(coar_df, "country", tmp_map)

    # Multi-country COAR rows (explode)
    if "country" in coar_df.columns:
        coar_df["__country_list"] = coar_df["country"].astype(str).apply(split_multi_countries)
        coar_df = coar_df.explode("__country_list", ignore_index=True)
        coar_df["country"] = coar_df["__country_list"].str.strip()
        coar_df.drop(columns=["__country_list"], inplace=True)

    # Optional: restrict COAR to CPD window
    coar_df = filter_coar_by_cpd_window(
        coar_df, cpd_df,
        window_years = int(seeds_json.get("coar_year_window", 0)) if isinstance(seeds_json, dict) else 0,
        explicit     = seeds_json.get("coar_year_filter") if isinstance(seeds_json, dict) else None
    )

    # Prune columns (perf)
    if perf["prune_columns"]:
        keep = [c for c in ["country","region","year","full_text"] if c in cpd_df.columns]
        cpd_df = cpd_df[keep]
        keep = [c for c in ["country","region","year","full_text"] if c in coar_df.columns]
        coar_df = coar_df[keep]

    # Validation
    required = ["country", "region", "year", "full_text"]
    for name, df in [("CPD", cpd_df), ("COAR", coar_df)]:
        missing = [c for c in required if c not in df.columns]
        if missing:
            st.error(f"{name} file is missing required columns: {missing}. Found: {list(df.columns)}")
            st.stop()
        if df["full_text"].isna().all():
            st.warning(f"{name}: no text found in the selected text column; results may be empty.")

    # Compile & score
    compiled = compile_seeds(topic_seeds)
    mm = "presence" if perf["perf_mode"] == "light" else perf["match_mode"]
    cpd_df  = ensure_topic_scores(cpd_df,  "full_text", compiled, topic_names, match_mode=mm, truncate_chars=perf["truncate_chars"])
    coar_df = ensure_topic_scores(coar_df, "full_text", compiled, topic_names, match_mode=mm, truncate_chars=perf["truncate_chars"])

    # Dominant topics
    cpd_dom = summarize_dominant(cpd_df, ["country", "region"], topic_names).rename(
        columns={"dominant_topic": "cpd_topic", "confidence": "cpd_confidence"}
    )
    if mode == "latest":
        coar_latest = pick_latest_rows(coar_df)
        coar_dom = summarize_dominant(coar_latest, ["country", "region"], topic_names)
    else:
        coar_dom = summarize_dominant(coar_df, ["country", "region"], topic_names)
    coar_dom = coar_dom.rename(columns={"dominant_topic": "coar_topic", "confidence": "coar_confidence"})

    # Diagnostics: one-sided countries after aliasing/explode/filter
    cpd_countries  = set(cpd_df["country"].dropna().astype(str).str.strip().unique())
    coar_countries = set(coar_df["country"].dropna().astype(str).str.strip().unique())
    only_in_coar = sorted(coar_countries - cpd_countries)
    only_in_cpd  = sorted(cpd_countries - coar_countries)

    # Merge (outer)
    merged = pd.merge(cpd_dom, coar_dom, on=["country"], how="outer", suffixes=("_cpd", "_coar"))
    def pick_region(row):
        for col in ["region_cpd", "region_coar"]:
            val = row.get(col)
            if isinstance(val, str) and val.strip():
                return val
        return row.get("region_cpd") or row.get("region_coar")
    if not merged.empty:
        merged["region"] = merged.apply(pick_region, axis=1)

    # CORE/THIN sets
    autod_core, autod_thin = choose_core_thin(
        cpd_dom.assign(country=cpd_dom.get("country")),
        coar_dom.assign(country=coar_dom.get("country")),
        topic_names,
        source=core_source,
        weights=core_source_weights,
        threshold=core_threshold
    )
    CORE_SET = core_override if core_override else autod_core
    THIN_SET = thin_override if thin_override else autod_thin

    # Alignment column choice (UI unchanged)
    st.markdown("### Alignment Column Selection")
    available_cols = [c for c in merged.columns if c != "alignment"]
    if not available_cols:
        st.warning("No data available to align. Please check your inputs.")
        st.stop()
    col1, col2 = st.columns(2)
    default_cpd_col  = "cpd_topic"  if "cpd_topic"  in available_cols else available_cols[0]
    default_coar_col = "coar_topic" if "coar_topic" in available_cols else available_cols[0]
    try:
        cpd_align_col  = col1.selectbox("Select CPD column for alignment",  options=available_cols,
                                        index=available_cols.index(default_cpd_col))
        coar_align_col = col2.selectbox("Select COAR column for alignment", options=available_cols,
                                        index=available_cols.index(default_coar_col))
    except Exception:
        cpd_align_col, coar_align_col = available_cols[0], available_cols[-1]

    # Compute alignment (missing-safe)
    if not merged.empty:
        merged["alignment"] = merged.apply(
            lambda r: categorize_alignment(
                r.get(cpd_align_col, None),
                r.get(coar_align_col, None),
                CORE_SET, THIN_SET, related_sym,
                gap_rules=gap_rules,
                family_map=family_map
            ),
            axis=1
        )
    else:
        merged["alignment"] = []

    # Outputs
    keep_cols = ["country", "region", cpd_align_col, "cpd_confidence", coar_align_col, "coar_confidence", "alignment"]
    for t in topic_names:
        ct = f"mean_{t}"
        if ct in merged.columns and ct not in keep_cols:
            keep_cols.append(ct)
    out_df = merged[keep_cols].sort_values(["region", "country"], na_position="last") if not merged.empty else merged

    st.subheader("Results")
    if out_df.empty:
        st.info("No rows to display. Check that your text columns contain content and topics are defined.")
    else:
        st.dataframe(out_df, use_container_width=True)

    if not perf["disable_summaries"]:
        by_region = out_df.pivot_table(index="region", columns="alignment", values="country",
                                       aggfunc="nunique", fill_value=0).reset_index() if not out_df.empty else pd.DataFrame(columns=["region"])
        cpd_name_for_summary = cpd_align_col if cpd_align_col != "cpd_topic" else "CPD dominant topic"
        by_topic = (out_df.rename(columns={cpd_align_col: "cpd_key"})
                    .pivot_table(index="cpd_key", columns="alignment", values="country",
                                 aggfunc="nunique", fill_value=0).reset_index()
                    .rename(columns={"cpd_key": cpd_name_for_summary})
                    if not out_df.empty else pd.DataFrame(columns=[cpd_name_for_summary]))
        st.subheader("Summary by Region")
        st.dataframe(by_region, use_container_width=True)
        st.subheader("Summary by CPD Key")
        st.dataframe(by_topic, use_container_width=True)
        st.download_button("Download alignment_summary_by_region.csv",
                           (by_region if 'by_region' in locals() else pd.DataFrame()).to_csv(index=False).encode("utf-8"),
                           file_name="alignment_summary_by_region.csv",
                           disabled=out_df.empty)
        st.download_button("Download alignment_summary_by_topic.csv",
                           (by_topic if 'by_topic' in locals() else pd.DataFrame()).to_csv(index=False).encode("utf-8"),
                           file_name="alignment_summary_by_topic.csv",
                           disabled=out_df.empty)

    st.download_button("Download alignment_results.csv", out_df.to_csv(index=False).encode("utf-8"),
                       file_name="alignment_results.csv", disabled=out_df.empty)

    # -------- Evidence extraction & download (sentence-level) --------
    evidence_df = pd.DataFrame()
    if ev_cfg["collect_evidence"]:
        try:
            evidence_df = collect_evidence(
                cpd_df, coar_df, merged, compiled, topic_names,
                cfg=ev_cfg, mode=mode, truncate_chars=perf.get("truncate_chars")
            )
        except Exception as e:
            evidence_df = pd.DataFrame()
            st.caption(f"⚠️ Evidence extraction error: {e}")

        st.download_button(
            "Download alignment_evidence_snippets.csv",
            evidence_df.to_csv(index=False).encode("utf-8"),
            file_name="alignment_evidence_snippets.csv",
            disabled=evidence_df.empty
        )
    # ---------------------------------------------------------------

    # Notes & diagnostics (captions only)
    for msg in (seeds_notes + related_notes):
        if msg:
            st.caption(f"ℹ️ {msg}")

    if sug_cpd_to_coar:
        preview = "; ".join([f"{a} ↔ {b} ({s})" for a,b,s in sug_cpd_to_coar[:6]])
        st.caption(f"🔎 Possible CPD→COAR name matches: {len(sug_cpd_to_coar)} — {preview}{' …' if len(sug_cpd_to_coar)>6 else ''}")
    if sug_coar_to_cpd:
        preview = "; ".join([f"{a} ↔ {b} ({s})" for a,b,s in sug_coar_to_cpd[:6]])
        st.caption(f"🔎 Possible COAR→CPD name matches: {len(sug_coar_to_cpd)} — {preview}{' …' if len(sug_coar_to_cpd)>6 else ''}")

    if only_in_coar:
        sample = ", ".join(only_in_coar[:10]) + (" …" if len(only_in_coar) > 10 else "")
        st.caption(f"ℹ️ Countries present in COAR only (no CPD row) after harmonization: {len(only_in_coar)} (e.g., {sample})")
    if only_in_cpd:
        sample = ", ".join(only_in_cpd[:10]) + (" …" if len(only_in_cpd) > 10 else "")
        st.caption(f"ℹ️ Countries present in CPD only (no COAR row) after harmonization: {len(only_in_cpd)} (e.g., {sample})")

    st.caption("© UNICEF — for every child")
else:
    st.info("Upload your files and click **Run alignment** to compute results.")
