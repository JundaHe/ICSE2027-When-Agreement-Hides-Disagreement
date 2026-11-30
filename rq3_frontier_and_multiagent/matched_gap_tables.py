"""
RQ3 tables in the RQ2 format: frontier and multi-agent judges against the matched held-out human.

For code summarization (3 raters, MA strata) and commit messages (6 raters, Range strata), per stratum:
  alpha_HH   multi-rater ordinal alpha among the K human raters
  alpha_ref  every rater held out in turn vs. the median of the other K-1, the K comparisons pooled
  alpha_HL   judge vs. the K-rater median                      (one column per judge)
  D_match  = alpha_ref - alpha_HL                              (positive = judge below a matched human)
Significance: item-level bootstrap (B=2000, items resampled jointly for alpha_ref and alpha_HL),
two-sided sign-bootstrap p = 2*min(P(D<=0), P(D>=0)), Benjamini-Hochberg over all cells of a table.

Readability is produced by ../rq2_matched_human/matched_human_readability.py; this script
only re-applies BH over that table's cells and formats it the same way.

Writes reports/rq3_matched_{cs,commit,readability}.csv and the three paper tables to tables/.
Run from this folder:  python matched_gap_tables.py [B]
"""
import json, re, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, krippendorff

warnings.filterwarnings("ignore")
B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
SEED = 20270601
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
T1, T2, T3 = ROOT / "task1_code_summarization", ROOT / "task2_commit_message", ROOT / "task3_code_readability"
FRONTIER = [("Claude", "anthropic_claude-opus-4_8"), ("Gemini", "google_gemini-3_1-pro-preview"), ("GPT-5.5", "openai_gpt-5_5")]
STRATA = ["All", "High", "Partial", "Low"]


def alpha(a, b):
    """Ordinal Krippendorff alpha for two complete rating vectors (same result as the krippendorff package)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    vals, inv = np.unique(np.concatenate([a, b]), return_inverse=True)
    V, n = len(vals), len(a)
    if V < 2: return np.nan
    ia, ib = inv[:n], inv[n:]
    o = np.zeros((V, V)); np.add.at(o, (ia, ib), 1.0); o = o + o.T
    nv = o.sum(1); cs = np.cumsum(nv)
    # ordinal metric: (sum_{g=c..k} n_g - (n_c + n_k)/2)^2
    lo, hi = np.minimum.outer(np.arange(V), np.arange(V)), np.maximum.outer(np.arange(V), np.arange(V))
    seg = cs[hi] - np.where(lo > 0, cs[lo - 1], 0.0)
    d = (seg - (nv[lo] + nv[hi]) / 2.0) ** 2; np.fill_diagonal(d, 0.0)
    den = (np.outer(nv, nv) * d).sum()
    return 1.0 - (nv.sum() - 1.0) * (o * d).sum() / den if den > 0 else np.nan


def multi(H):
    """Multi-rater ordinal Krippendorff alpha among the columns (raters) of H; nan if it is undefined."""
    try: return float(krippendorff.alpha(reliability_data=np.asarray(H, float).T, level_of_measurement="ordinal"))
    except Exception: return np.nan


def ref_pairs(H):
    K = H.shape[1]
    return (np.concatenate([H[:, k] for k in range(K)]),
            np.concatenate([np.median(np.delete(H, k, axis=1), axis=1) for k in range(K)]))


def cells(H, J, strat, tag, seed):
    """Per stratum: N, alpha_ref, and for each judge alpha_HL, D_match and the bootstrap p."""
    rows = []
    for si, s in enumerate(STRATA):
        idx = np.arange(len(H)) if s == "All" else np.where(strat == s)[0]
        h = H[idx]; med = np.median(h, axis=1); a_ref = alpha(*ref_pairs(h)); a_hh = multi(h); n = len(idx)
        rng = np.random.default_rng(seed + si); bs = [rng.integers(0, n, n) for _ in range(B)]
        ref_b = np.array([alpha(*ref_pairs(h[b])) for b in bs])
        for jn, j in J.items():
            jj = j[idx]; a_hl = alpha(jj, med)
            d = ref_b - np.array([alpha(jj[b], med[b]) for b in bs]); d = d[~np.isnan(d)]
            p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())) if len(d) else np.nan
            lo, hi = np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan)
            rows.append(dict(**tag, stratum=s, n=n, judge=jn, a_hh=a_hh, a_ref=a_ref, a_hl=a_hl, d_match=a_ref - a_hl, p=p, lo=lo, hi=hi))
    return rows


def bh(df):
    p = df.p.to_numpy(); ok = ~np.isnan(p); q = np.full(len(p), np.nan); pv = p[ok]; o = np.argsort(pv); k = len(pv)
    qq = np.empty(k); qq[o] = np.minimum.accumulate((pv[o] * k / np.arange(1, k + 1))[::-1])[::-1]; q[ok] = np.minimum(qq, 1.0)
    df["q"] = q; return df


def check_alpha():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a = rng.integers(1, 6, 80).astype(float); b = np.round(rng.normal(3, 1, 80) * 2) / 2
        ref = krippendorff.alpha(reliability_data=np.array([a, b]), level_of_measurement="ordinal")
        assert abs(alpha(a, b) - ref) < 1e-9, (alpha(a, b), ref)


# ------------------------------------------------------------------ panels (human matrix, strata, judge vectors)
def cs_panels():
    """Yield (tag, H, strata, {judge: scores}) for each language x criterion of code summarization."""
    for lang in ("Java", "Python"):
        bench = pd.read_csv(T1 / "benchmarks" / f"CS-benchmark-{lang}.csv"); n = len(bench)
        J = {}
        for name, folder in FRONTIER:
            d = pd.DataFrame([json.loads(l) for l in open(T1 / "judge_scores_frontier" / folder / lang / "scores.jsonl") if l.strip()])
            d = d.sort_values("_row").reset_index(drop=True); assert list(d["_row"]) == list(range(n))
            for c in ("CA", "Conciseness", "Fluency"):   # same items as the benchmark rows
                assert (d[[f"{c}_{i}" for i in (1, 2, 3)]].to_numpy() == bench[[f"{c}_{i}" for i in (1, 2, 3)]].to_numpy()).all()
            J[name] = d
        for name, folder, cm in (("CodeVisionary", "codevisionary_fsas", {"CA": "average_content_adequacy", "Conciseness": "average_conciseness", "Fluency": "average_fluency"}),
                                 ("SE-Jury", "se_jury", {"CA": "final_content_adequacy", "Conciseness": "final_conciseness", "Fluency": "final_fluency"})):
            d = pd.read_csv(T1 / "structured_methods" / folder / "scores.csv"); d = d[d.language == lang].copy()
            d["_row"] = d["id"].map(lambda x: int(re.search(r"_(\d+)$", str(x)).group(1)))
            d = d.sort_values("_row").reset_index(drop=True); assert list(d["_row"]) == list(range(n))
            J[name] = d.rename(columns={v: f"{k}_llm" for k, v in cm.items()})
        for crit in ("CA", "Conciseness", "Fluency"):
            H = bench[[f"{crit}_{i}" for i in (1, 2, 3)]].to_numpy(float)
            nm = (H == np.median(H, axis=1)[:, None]).sum(1)
            strat = np.where(nm == 3, "High", np.where(nm == 2, "Partial", "Low"))
            yield dict(lang=lang, criterion=crit), H, strat, {k: np.clip(np.round(v[f"{crit}_llm"].to_numpy(float)), 1, 5) for k, v in J.items()}


def commit_panels():
    """Yield (tag, H, strata, {judge: scores}) for What and Why (developer pool, 400 messages)."""
    hum = pd.read_csv(T2 / "data" / "CM-benchmark.csv"); dev = hum[hum.msg_type == "developer"].reset_index(drop=True)
    assert len(dev) == 400 and dev.hash.nunique() == 400
    J = {}
    g = pd.read_csv(T2 / "judge_scores" / "RQ1_unified" / "gpt-4-0613:Few-shot+CoT+unified.csv")   # released best judge (RQ2)
    g["what"] = g[[c for c in g.columns if "What_v" in c]].mean(axis=1); g["why"] = g[[c for c in g.columns if "Why_v" in c]].mean(axis=1)
    J["GPT-4"] = dev[["hash"]].merge(g[["hash", "what", "why"]].drop_duplicates("hash"), on="hash", how="left")
    for name, folder in FRONTIER:
        d = pd.DataFrame([json.loads(l) for l in open(T2 / "judge_scores_frontier" / folder / "scores.jsonl") if l.strip()])
        d = d[d.msg_type == "developer"].copy(); d["hash"] = d["id"].str.rsplit("_", n=1).str[0]
        J[name] = dev[["hash"]].merge(d.rename(columns={"What_llm": "what", "Why_llm": "why"})[["hash", "what", "why"]], on="hash", how="left")
    for name, folder, cw, cy in (("CodeVisionary", "codevisionary_fsas", "average_what", "average_why"), ("SE-Jury", "se_jury", "final_what_score", "final_why_score")):
        d = pd.read_csv(T2 / "structured_methods" / folder / "scores.csv")
        if "hash" not in d.columns: d["hash"] = d["id"].str.replace("commit_message_", "", regex=False).str.rsplit("_", n=1).str[0]
        J[name] = dev[["hash"]].merge(d.rename(columns={cw: "what", cy: "why"})[["hash", "what", "why"]].drop_duplicates("hash"), on="hash", how="left")
    for crit in ("what", "why"):
        H = dev[[f"{crit}_{i}" for i in range(1, 7)]].to_numpy(float); rg = H.max(1) - H.min(1)
        strat = np.where(rg == 0, "High", np.where(rg == 1, "Partial", "Low"))
        jj = {k: v[crit].to_numpy(float) for k, v in J.items()}
        assert not any(np.isnan(v).any() for v in jj.values())
        yield dict(criterion=crit), H, strat, jj


def cs_table():
    rows = []
    for i, (tag, H, strat, J) in enumerate(cs_panels()):
        rows += cells(H, J, strat, tag, SEED + 100 * i)
    return bh(pd.DataFrame(rows))


def commit_table():
    rows = []
    for i, (tag, H, strat, J) in enumerate(commit_panels()):
        rows += cells(H, {k: v for k, v in J.items() if k != "GPT-4"}, strat, tag, SEED + 5000 + 100 * i)
    return bh(pd.DataFrame(rows))


# ------------------------------------------------------------------ readability (already computed)
def readability_table():
    d = pd.read_csv(ROOT / "rq2_matched_human" / "reports" / "matched_human_readability.csv")
    d = d[~d.judge.str.startswith("Mistral")].copy()
    d["judge"] = d.judge.replace({"Claude Opus 4.8": "Claude", "Gemini 3.1 Pro": "Gemini"})
    d = d.rename(columns={"p_match": "p"})[["judge", "stratum", "n", "a_hh", "a_ref", "a_hl", "d_match", "p"]]
    return bh(d.reset_index(drop=True))


JUDGES = ["Claude", "Gemini", "GPT-5.5", "CodeVisionary", "SE-Jury"]
WIDE = ["Opus 4.8", "\\makecell{Gemini\\\\3.1 Pro}", "GPT-5.5", "CodeVisionary", "SE-Jury"]      # column headers
NARROW = ["Opus 4.8", "Gem.", "GPT-5.5", "\\makecell{Code\\\\Visionary}", "SE-Jury"]               # commit table
MARK = "\\textsuperscript{$\\downarrow$}", "\\textsuperscript{$\\uparrow$}"
CAP = ("Agreement with the pooled human label ($\\alpha_{\\text{H-L}}$) of frontier and multi-agent judges on %s, with human--human "
       "agreement ($\\alpha_{\\text{H-H}}$) and the matched human baseline ($\\alpha_{\\text{ref}}$). %sArrows mark scores significantly "
       "below ($\\downarrow$) or above ($\\uparrow$) the matched baseline ($q<0.05$).")


def cell(r):
    v = f"{r.a_hl:.2f}".replace("-0.00", "0.00")
    return v + (MARK[0] if r.d_match > 0 else MARK[1]) if r.q < 0.05 else v + "\\phantom{" + MARK[0] + "}"


def block(g, s):
    r = g[g.stratum == s]; f = r.iloc[0]
    return [str(int(f.n)), f"{f.a_hh:.2f}", f"{f.a_ref:.2f}"] + [cell(r[r.judge == j].iloc[0]) for j in JUDGES]


def cols(names):
    return "\\textbf{N} & $\\alpha_{\\text{H-H}}$ & $\\alpha_{\\text{ref}}$ & " + " & ".join(names)


def write_tex(out, cs, cm, rd):
    # code summarization
    L = ["\\begin{table*}[t]", "  \\centering", "  \\caption{" + CAP % ("code summarization", "") + "}", "  \\label{tab:rq3_cs}", "  \\setlength{\\tabcolsep}{3.5pt}", "  \\footnotesize",
         "  \\begin{adjustbox}{max width=\\textwidth}", "  \\begin{tabular}{ll rrr rrrrr !{\\hspace{6pt}} rrr rrrrr}", "    \\toprule",
         "    \\multirow{2}{*}{\\textbf{Crit.}} & \\multirow{2}{*}{\\textbf{Stratum}} & \\multicolumn{8}{c}{\\textbf{Java}} & \\multicolumn{8}{c}{\\textbf{Python}} \\\\",
         "    \\cmidrule(lr){3-10}\\cmidrule(lr){11-18}", "     &  & " + cols(WIDE) + " & " + cols(WIDE) + " \\\\", "    \\midrule"]
    for ci, (crit, short) in enumerate((("CA", "CA"), ("Conciseness", "Conc."), ("Fluency", "Flu."))):
        for si, s in enumerate(STRATA):
            row = [("\\multirow{4}{*}{%s}" % short) if si == 0 else "", s]
            for lang in ("Java", "Python"): row += block(cs[(cs.lang == lang) & (cs.criterion == crit)], s)
            L.append("    " + " & ".join(row) + " \\\\")
        L.append("    \\bottomrule" if ci == 2 else "    \\midrule")
    L += ["  \\end{tabular}", "  \\end{adjustbox}", "\\end{table*}"]; (out / "rq3_cs_frontier.tex").write_text("\n".join(L) + "\n")
    # commit
    L = ["\\begin{table*}[t]", "  \\centering", "  \\caption{" + CAP % ("commit message generation", "Gem. denotes Gemini~3.1~Pro. ") + "}", "  \\label{tab:rq3_commit}", "  \\setlength{\\tabcolsep}{4pt}", "  \\footnotesize",
         "  \\begin{adjustbox}{max width=\\textwidth}", "  \\begin{tabular}{l rrr rrrrr !{\\hspace{6pt}} rrr rrrrr}", "    \\toprule",
         "    \\multirow{2}{*}{\\textbf{Stratum}} & \\multicolumn{8}{c}{\\textbf{What}} & \\multicolumn{8}{c}{\\textbf{Why}} \\\\",
         "    \\cmidrule(lr){2-9}\\cmidrule(lr){10-17}", "     & " + cols(NARROW) + " & " + cols(NARROW) + " \\\\", "    \\midrule"]
    for s in STRATA:
        row = [s]
        for crit in ("what", "why"): row += block(cm[cm.criterion == crit], s)
        L.append("    " + " & ".join(row) + " \\\\")
    L += ["    \\bottomrule", "  \\end{tabular}", "  \\end{adjustbox}", "\\end{table*}"]; (out / "rq3_commit_frontier.tex").write_text("\n".join(L) + "\n")
    # readability
    L = ["\\begin{table}[!htb]", "  \\centering", "  \\caption{" + CAP % ("code readability", "") + "}", "  \\label{tab:rq3_readability}", "  \\setlength{\\tabcolsep}{3pt}", "  \\footnotesize",
         "  \\begin{adjustbox}{max width=\\columnwidth}", "  \\begin{tabular}{l rrr rrrrr}", "    \\toprule",
         "    \\textbf{Stratum} & " + cols(WIDE) + " \\\\", "    \\midrule"]
    for s in STRATA: L.append("    " + " & ".join([s] + block(rd, s)) + " \\\\")
    L += ["    \\bottomrule", "  \\end{tabular}", "  \\end{adjustbox}", "\\end{table}"]; (out / "rq3_readability_frontier.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    check_alpha()
    (HERE / "reports").mkdir(exist_ok=True); (HERE / "tables").mkdir(exist_ok=True); res = {}
    for name, fn in (("cs", cs_table), ("commit", commit_table), ("readability", readability_table)):
        df = res[name] = fn(); df.to_csv(HERE / "reports" / f"rq3_matched_{name}.csv", index=False)
        print(f"{name}: {int((df.q < 0.05).sum())}/{len(df)} cells with q<0.05 "
              f"(below human: {int(((df.q < 0.05) & (df.d_match > 0)).sum())}, above: {int(((df.q < 0.05) & (df.d_match < 0)).sum())})")
    write_tex(HERE / "tables", res["cs"], res["commit"], res["readability"])
