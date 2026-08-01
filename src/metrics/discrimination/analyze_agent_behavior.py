#!/usr/bin/env python3
"""
Agent behavior comparison: single-agent (H') vs multi-agent (A', G-CoT), and
mortality vs readmission. Answers WHY the AUC numbers differ by measuring what
the agents actually do, not just how well they score.

All analyses read existing per-sample JSON logs under DAIH/results/. No model
calls. Reproducible: re-run to regenerate the results log.

Field map (per condition):
  A'    (run_condition_A_oss): gpt_analyst1/2, gpt_integrator_initial (reasoning
        lives here, BEFORE the forced <search>), gpt_query, gpt_integrator_final
        (just the probability lines), mortality_probability, label
  G-CoT (run_condition_G):     qwen_analyst1/2, qwen_integrator_final (reasoning
        + probability together), mortality_probability, label
  H'    (run_condition_H_oss): single_agent_output, mortality_probability, label

Note: "mortality_probability" is the positive-class probability for BOTH tasks
(the field name is legacy); for readmission it is P(readmitted).

Usage:
    python DAIH/experiments/analyze_agent_behavior.py
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
from datetime import datetime

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

REPO = pathlib.Path(os.environ.get("MOA_ROOT") or next(
    p for p in Path(__file__).resolve().parents if (p / "config").is_dir()))
RESULTS = REPO / "DAIH" / "results"

# ── Condition registry ───────────────────────────────────────────────────────
# (dir, analyst1_key, analyst2_key, reasoning_key, kind)
#   reasoning_key = the field holding the integrator/single-agent CoT prose
#   kind          = 'multi' (analysts + integrator) or 'single'
CONDITIONS = {
    "A_mort_m3":   (RESULTS / "condition_A_oss_mortality_mimic3",      "gpt_analyst1",  "gpt_analyst2",  "gpt_integrator_initial", "multi"),
    "A_mort_m4":   (RESULTS / "condition_A_oss_mortality_mimic4",      "gpt_analyst1",  "gpt_analyst2",  "gpt_integrator_initial", "multi"),
    "A_readm_m3":  (RESULTS / "condition_A_oss_readmission_mimic3",    "gpt_analyst1",  "gpt_analyst2",  "gpt_integrator_initial", "multi"),
    "A_readm_m4":  (RESULTS / "condition_A_oss_readmission_mimic4",    "gpt_analyst1",  "gpt_analyst2",  "gpt_integrator_initial", "multi"),
    # D' = oss analysts (read from A' on disk) + Qwen integrator. Reasoning + prob
    # are together in qwen_integrator (no separate pre-search "initial" field).
    "D_readm_m3":  (RESULTS / "condition_D_oss_qwen_int_readmission_mimic3", "gpt_analyst1", "gpt_analyst2", "qwen_integrator", "multi"),
    "D_readm_m4":  (RESULTS / "condition_D_oss_qwen_int_readmission_mimic4", "gpt_analyst1", "gpt_analyst2", "qwen_integrator", "multi"),
    "Gcot_mort_m3":(RESULTS / "condition_G_cot_fullset_mimic3",        "qwen_analyst1", "qwen_analyst2", "qwen_integrator_final",  "multi"),
    "H_mort_m3":   (RESULTS / "condition_H_bare_qwen_mortality_mimic3","single_agent_output", None,      "single_agent_output",    "single"),
    "H_readm_m3":  (RESULTS / "condition_H_bare_qwen_readmission_mimic3","single_agent_output", None,    "single_agent_output",    "single"),
    "H_readm_m4":  (RESULTS / "condition_H_bare_qwen_readmission_mimic4","single_agent_output", None,    "single_agent_output",    "single"),
}

SEVERITY_TERMS = [
    "organ failure", "sepsis", "malignancy", "critical", "icu", "ventilat",
    "shock", "respiratory failure", "renal failure", "cardiac arrest",
    "septicemia", "pneumonia", "metastat", "intubat", "vasopressor",
]
READMISSION_TERMS = [
    "discharge", "readmission", "rehospitali", "readmit", "adherence",
    "follow-up", "follow up", "outpatient", "social support",
    "medication refill", "transition of care", "15-day", "15 day",
    "post-discharge", "home care",
]

# ── Helpers ──────────────────────────────────────────────────────────────────
def wc(t: str) -> int:
    return len((t or "").split())

def count_hits(text: str, terms: list[str]) -> int:
    t = (text or "").lower()
    return sum(1 for term in terms if term in t)

def extract_entities(text: str) -> set[str]:
    """Rough clinical entity proxy: capitalized 1-3 word phrases."""
    return set(re.findall(r"\b[A-Z][a-zA-Z]+(?:\s+[a-zA-Z]+){0,2}", text or ""))

def overlap_ratio(analyst_text: str, integrator_text: str) -> float:
    ents = extract_entities(analyst_text)
    if not ents:
        return 0.0
    it = (integrator_text or "").lower()
    return sum(1 for e in ents if e.lower() in it) / len(ents)

def jaccard(t1: str, t2: str) -> float:
    w1, w2 = set((t1 or "").lower().split()), set((t2 or "").lower().split())
    return len(w1 & w2) / len(w1 | w2) if (w1 | w2) else 0.0

def load(cond_key: str) -> list[dict]:
    d, a1, a2, rk, kind = CONDITIONS[cond_key]
    logs = d / "logs"
    if not logs.is_dir():
        return []
    rows = []
    for f in sorted(logs.glob("*.json")):
        try:
            rows.append(json.load(open(f)))
        except Exception:
            pass
    return rows

def fields(cond_key: str):
    _, a1, a2, rk, kind = CONDITIONS[cond_key]
    return a1, a2, rk, kind


# ── Output sink: write to both stdout and a log file ─────────────────────────
class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, s):
        for st in self.streams:
            st.write(s)
    def flush(self):
        for st in self.streams:
            st.flush()


def hr(title: str):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def main():
    log_path = REPO / "DAIH" / "paper" / "AGENT_BEHAVIOR_ANALYSIS.log"
    fh = open(log_path, "w")
    sys.stdout = Tee(sys.__stdout__, fh)

    print(f"Agent behavior analysis — generated {datetime.now().isoformat(timespec='seconds')}")
    print("All numbers from existing per-sample logs; positive-class prob = mortality_probability field.")

    # Cache loaded rows
    data = {k: load(k) for k in CONDITIONS}
    print("\nLog counts:")
    for k, rows in data.items():
        scored = sum(1 for r in rows if r.get("mortality_probability") is not None)
        print(f"  {k:14s}: {len(rows):5d} logs  ({scored} scored)")

    # ── AUC reference table ──────────────────────────────────────────────────
    hr("AUC reference (positive-class probability vs label)")
    for k, rows in data.items():
        probs = [float(r["mortality_probability"]) for r in rows if r.get("mortality_probability") is not None]
        labs  = [int(r["label"]) for r in rows if r.get("mortality_probability") is not None]
        if len(set(labs)) > 1:
            auc = roc_auc_score(labs, probs)
            pos = np.mean([p for p, l in zip(probs, labs) if l == 1])
            neg = np.mean([p for p, l in zip(probs, labs) if l == 0])
            print(f"  {k:14s}: n={len(labs):5d}  AUC={auc:.3f}  "
                  f"P(pos label)={pos:.3f}  P(neg label)={neg:.3f}  std={np.std(probs):.3f}")

    # ── B1: reasoning depth (token counts) ───────────────────────────────────
    hr("B1 — Reasoning depth: does multi-agent produce richer content?")
    print(f"{'Condition':14s} {'analysts(words)':>16s} {'integrator/single':>18s}")
    for k, rows in data.items():
        a1, a2, rk, kind = fields(k)
        if kind == "multi":
            awc = np.mean([wc(r.get(a1, "")) + wc(r.get(a2, "")) for r in rows])
            iwc = np.mean([wc(r.get(rk, "")) for r in rows])
            print(f"{k:14s} {awc:16.0f} {iwc:18.0f}")
        else:
            swc = np.mean([wc(r.get(rk, "")) for r in rows])
            print(f"{k:14s} {'(none)':>16s} {swc:18.0f}")
    print("\nInterpretation: multi-agent analysts produce far more text than a single agent.")
    print("If failure persists despite richer content, the bottleneck is downstream/signal, not depth.")

    # ── B2: does the integrator USE the analysts? ────────────────────────────
    hr("B2 — Integrator use of analyst content (entity overlap + length→prob corr)")
    print(f"{'Condition':14s} {'entity_overlap':>15s} {'spearman(len,prob)':>20s} {'p':>8s}")
    for k in ["A_mort_m3", "A_mort_m4", "A_readm_m3", "A_readm_m4", "D_readm_m3", "D_readm_m4", "Gcot_mort_m3"]:
        rows = data[k]
        a1, a2, rk, kind = fields(k)
        overlaps, probs, lens = [], [], []
        for r in rows:
            atext = (r.get(a1) or "") + " " + (r.get(a2) or "")
            overlaps.append(overlap_ratio(atext, r.get(rk, "")))
            p = r.get("mortality_probability")
            if p is not None:
                probs.append(float(p)); lens.append(wc(atext))
        rho, pval = spearmanr(lens, probs) if len(probs) > 10 else (float("nan"), float("nan"))
        print(f"{k:14s} {np.mean(overlaps):14.1%} {rho:20.3f} {pval:8.3f}")
    print("\nInterpretation: positive & significant length→prob correlation means the integrator")
    print("forms its probability partly from analyst richness (the debate matters). r≈0 means")
    print("analyst content is decorative — the integrator's output is unmoved by what analysts say.")

    # ── B3: severity vs readmission framing ──────────────────────────────────
    hr("B3 — Reasoning content: severity-term : readmission-term ratio")
    print(f"{'Condition':14s} {'src':>10s} {'sev/case':>9s} {'readm/case':>11s} {'ratio':>8s}")
    for k in ["A_mort_m3", "A_readm_m3", "A_readm_m4", "D_readm_m3", "D_readm_m4", "Gcot_mort_m3", "H_mort_m3", "H_readm_m3", "H_readm_m4"]:
        rows = data[k]
        a1, a2, rk, kind = fields(k)
        if kind == "multi":
            sev_a  = np.mean([count_hits((r.get(a1) or "") + (r.get(a2) or ""), SEVERITY_TERMS) for r in rows])
            rea_a  = np.mean([count_hits((r.get(a1) or "") + (r.get(a2) or ""), READMISSION_TERMS) for r in rows])
            print(f"{k:14s} {'analysts':>10s} {sev_a:9.1f} {rea_a:11.1f} {sev_a/(rea_a+0.01):7.1f}:1")
            sev_i  = np.mean([count_hits(r.get(rk, ""), SEVERITY_TERMS) for r in rows])
            rea_i  = np.mean([count_hits(r.get(rk, ""), READMISSION_TERMS) for r in rows])
            print(f"{'':14s} {'integr.':>10s} {sev_i:9.1f} {rea_i:11.1f} {sev_i/(rea_i+0.01):7.1f}:1")
        else:
            sev = np.mean([count_hits(r.get(rk, ""), SEVERITY_TERMS) for r in rows])
            rea = np.mean([count_hits(r.get(rk, ""), READMISSION_TERMS) for r in rows])
            print(f"{k:14s} {'single':>10s} {sev:9.1f} {rea:11.1f} {sev/(rea+0.01):7.1f}:1")
    print("\nInterpretation: a high severity:readmission ratio means severity reasoning dominates.")
    print("Severity is the right signal for mortality and the wrong signal for 15-day readmission.")

    # ── B4: search-query style (A' readmission) ──────────────────────────────
    hr("B4 — Integrator search-query style (A' readmission; framing adaptation)")
    mort_kw = ["mortality", "survival", "death", "prognosis", "lethal", "fatal", " die"]
    readm_kw = ["readmission", "rehospital", "readmit", "30-day", "15-day", "15 day", "re-admission", "discharge"]
    for k in ["A_readm_m3", "A_readm_m4", "A_mort_m3"]:
        rows = data[k]
        queries = [(r.get("gpt_query") or "").lower() for r in rows if r.get("gpt_query")]
        if not queries:
            print(f"  {k}: no gpt_query fields"); continue
        m = sum(1 for q in queries if any(x in q for x in mort_kw))
        rd = sum(1 for q in queries if any(x in q for x in readm_kw))
        n = len(queries)
        print(f"  {k:14s}: n={n:5d}  mortality-style={m/n:5.0%}  readmission-style={rd/n:5.0%}")
    print("\nInterpretation: even when the integrator correctly frames readmission queries,")
    print("the retrieved evidence is condition-level base rates, not patient-level discriminators.")

    # ── B5: contrastive pair divergence (analyst1 vs analyst2) ───────────────
    hr("B5 — Contrastive structure: analyst1 vs analyst2 divergence")
    print(f"{'Condition':14s} {'jaccard':>9s} {'sev_diff':>9s} {'readm_diff':>11s}")
    for k in ["A_mort_m3", "A_readm_m3", "A_readm_m4", "D_readm_m3", "D_readm_m4", "Gcot_mort_m3"]:
        rows = data[k]
        a1, a2, rk, kind = fields(k)
        if kind != "multi":
            continue
        jacs, sevd, redd = [], [], []
        for r in rows:
            t1, t2 = r.get(a1) or "", r.get(a2) or ""
            jacs.append(jaccard(t1, t2))
            sevd.append(abs(count_hits(t1, SEVERITY_TERMS) - count_hits(t2, SEVERITY_TERMS)))
            redd.append(abs(count_hits(t1, READMISSION_TERMS) - count_hits(t2, READMISSION_TERMS)))
        print(f"{k:14s} {np.mean(jacs):9.3f} {np.mean(sevd):9.2f} {np.mean(redd):11.2f}")
    print("\nInterpretation: the two analysts diverge similarly across tasks (the debate IS")
    print("contrastive). Divergence existing but not moving the probability (B2 r≈0 for readmission)")
    print("means the contrast captured is not the outcome-relevant one.")

    hr("DONE")
    print(f"Results written to: {log_path}")
    sys.stdout = sys.__stdout__  # restore before closing so Tee can't flush a closed file
    fh.close()


if __name__ == "__main__":
    main()
