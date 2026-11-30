"""
HCA within each consensus stratum (High / Partial / Low), for the released best judge of each
benchmark, the three frontier judges and the two multi-agent methods.

HCA restricted to a stratum uses the per-item quantities of the full panel (C_i, D_i, D^rnd_i, w_i;
the random marginal is the benchmark-wide one) and sums them over the stratum's items only.
Also reported per stratum: the share of items and the share of HCA's total weight
sum_i w_i (D^rnd_i - C_i) that the stratum carries.
Threshold-free check: rho_w_c is the Spearman correlation, over the items of a panel, between the
weight w_i and the annotators' pairwise disagreement C_i.
zero_weight_share: share of the stratum's items with w_i = 0 (they do not count in HCA).

Writes reports/hca_by_stratum.csv and tables/hca_weights.tex (paper table tab:hca_weights).  Run from this folder:  python hca_by_stratum.py [B]
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rq3_frontier_and_multiagent"))
import matched_gap_tables as M   # panels and strata shared with RQ3

B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
STRATA = ["All", "High", "Partial", "Low"]


def parts(H):
    K = H.shape[1]; v, c = np.unique(H, return_counts=True); p = c / c.sum()
    C = np.abs(H[:, :, None] - H[:, None, :]).sum((1, 2)) / (K * (K - 1))
    Dr = sum(pi * np.abs(vi - H).mean(1) for vi, pi in zip(v, p))
    return C, Dr, np.maximum(0.0, Dr - C)


def hca(C, Dr, W, D, idx):
    den = (W[idx] * (Dr[idx] - C[idx])).sum()
    return 1 - (W[idx] * (D[idx] - C[idx])).sum() / den if den > 1e-9 else np.nan


def panel_rows(tag, H, strat, J, seed):
    C, Dr, W = parts(H); tot = (W * (Dr - C)).sum(); rows = []; rho = spearmanr(W, C)[0]
    for si, s in enumerate(STRATA):
        base = np.ones(len(H), bool) if s == "All" else strat == s
        for jn, j in J.items():
            idx = np.where(base & ~np.isnan(j))[0]; D = np.abs(H - np.nan_to_num(j)[:, None]).mean(1)
            rng = np.random.default_rng(seed + si); bs = np.array([hca(C, Dr, W, D, rng.choice(idx, len(idx))) for _ in range(B)])
            lo, hi = np.nanpercentile(bs, [2.5, 97.5]) if np.isfinite(bs).sum() > 10 else (np.nan, np.nan)
            rows.append(dict(**tag, stratum=s, judge=jn, n=int(base.sum()), item_share=base.mean(), zero_weight_share=(W[base] == 0).mean(), rho_w_c=rho,
                             weight_share=(W[base] * (Dr[base] - C[base])).sum() / tot, hca=hca(C, Dr, W, D, idx), lo=lo, hi=hi))
    return rows


def cs_released(lang):
    """GPT-4-turbo zero-shot (released by the source study), aligned to the benchmark rows."""
    b = pd.read_csv(M.T1 / "benchmarks" / f"CS-benchmark-{lang}.csv")
    d = pd.read_csv(M.T1 / "released_judges" / f"csdata4visualization_{lang.lower()}.csv")
    m = b[["target_id", "generated_by"]].merge(d, on=["target_id", "generated_by"], how="left"); assert len(m) == len(b)
    return {c: np.clip(np.round(pd.to_numeric(m[f"gpt-4-turbo_{c}"], errors="coerce").to_numpy(float)), 1, 5) for c in ("CA", "Conciseness", "Fluency")}


def readability_panel():
    T3 = M.T3; S = pd.read_csv(T3 / "data" / "scalabrino" / "scores.csv"); SC = list(S.columns[1:]); X = S.iloc[:, 1:].to_numpy(float)
    ds = pd.read_csv(T3 / "data" / "coreeval_snippets" / "Scalabrino_java_Code.csv")
    H = np.array([X[:, SC.index(f"Snippet{int(s)}")] for s in ds.snippet_id]); sids = ds.snippet_id.astype(int).to_numpy()
    ma = (H == np.median(H, axis=1)[:, None]).sum(1) / 9
    strat = np.where(ma >= 5 / 9, "High", np.where(ma >= 3 / 9, "Partial", "Low")); acc = {}
    for ch in pd.read_csv(T3 / "judge_results" / "readability_results.csv", usecols=["dataset", "prompt_type", "snippet_id", "model_name", "normalized_score", "likert_category"], chunksize=300000, low_memory=False):
        ch = ch[(ch.dataset == "Scalabrino") & (ch.prompt_type == "ZSL") & (ch.model_name == "MISTRAL") & (ch.likert_category != "invalid")].dropna(subset=["normalized_score"])
        for s, g in ch.groupby("snippet_id"):
            a = acc.setdefault(int(s), [0.0, 0]); a[0] += g.normalized_score.sum(); a[1] += len(g)
    J = {"Mistral Large": np.array([acc[s][0] / acc[s][1] if s in acc else np.nan for s in sids])}
    for name, folder in M.FRONTIER:
        sc = pd.DataFrame([json.loads(l) for l in open(T3 / "judge_scores_frontier" / folder / "scores.jsonl")])
        per = sc.groupby("snippet_id")["normalized_score"].mean(); J[name] = np.array([per.get(s, np.nan) for s in sids], float)
    for name, folder in (("CodeVisionary", "codevisionary_fsas"), ("SE-Jury", "se_jury")):
        df = pd.read_csv(T3 / "structured_methods" / folder / "scores.csv"); df = df[df["code_type"] == "code"]
        if "invalid" in df.columns: df = df[~df["invalid"].astype(str).str.lower().isin(["true", "1"])]
        per = df.dropna(subset=["normalized_score"]).groupby("snippet_id")["normalized_score"].mean(); J[name] = np.array([per.get(s, np.nan) for s in sids], float)
    return dict(task="Readability", criterion="Readability"), H, strat, J


def write_weights_tex(df, path):
    """Paper table tab:hca_weights: share of items and of HCA weight (%) per stratum."""
    x = df.drop_duplicates(["task", "criterion", "stratum"]); pc = lambda v: f"{100 * v:.0f}"
    NAME = {"CS-Java": "Code Summ. (Java)", "CS-Python": "Code Summ. (Python)", "Commit": "Commit Msg.", "Readability": "Readability"}
    CRIT = {"CA": "Content Adequacy", "Conciseness": "Conciseness", "Fluency": "Fluency", "what": "What", "why": "Why", "Readability": "Readability"}
    L = ["\\begin{table}[t]", "  \\centering", "  \\caption{Share of items and share of HCA weight (\\%) in each consensus stratum.}",
         "  \\label{tab:hca_weights}", "  \\footnotesize", "  \\setlength{\\tabcolsep}{3.5pt}", "  \\begin{adjustbox}{max width=\\columnwidth}",
         "  \\begin{tabular}{ll rr rr rr}", "    \\toprule",
         "    & & \\multicolumn{2}{c}{\\textbf{High}} & \\multicolumn{2}{c}{\\textbf{Partial}} & \\multicolumn{2}{c}{\\textbf{Low}} \\\\",
         "    \\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
         "    \\textbf{Benchmark} & \\textbf{Criterion} & Items & Weight & Items & Weight & Items & Weight \\\\", "    \\midrule"]
    last = None
    for (t, c), g in x[x.stratum != "All"].groupby(["task", "criterion"], sort=False):
        grp = t.split("-")[0]
        if last and grp != last: L.append("    \\midrule")
        last = grp; g = g.set_index("stratum")
        L.append(f"    {NAME[t]} & {CRIT[c]} & " + " & ".join(f"{pc(g.item_share[s])} & {pc(g.weight_share[s])}" for s in STRATA[1:]) + " \\\\")
    L += ["    \\bottomrule", "  \\end{tabular}", "  \\end{adjustbox}", "\\end{table}"]
    Path(path).parent.mkdir(exist_ok=True); Path(path).write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    rows = []; seed = 20270901; rel = {}
    for tag, H, strat, J in M.cs_panels():
        rel.setdefault(tag["lang"], cs_released(tag["lang"]))
        J = {"GPT-4-turbo": rel[tag["lang"]][tag["criterion"]], **J}
        rows += panel_rows(dict(task=f"CS-{tag['lang']}", criterion=tag["criterion"]), H, strat, J, seed); seed += 10
    for tag, H, strat, J in M.commit_panels():
        rows += panel_rows(dict(task="Commit", criterion=tag["criterion"]), H, strat, J, seed); seed += 10
    rows += panel_rows(*readability_panel(), seed)
    df = pd.DataFrame(rows); (HERE / "reports").mkdir(exist_ok=True); df.to_csv(HERE / "reports" / "hca_by_stratum.csv", index=False)
    write_weights_tex(df, HERE / "tables" / "hca_weights.tex")
    pd.set_option("display.width", 250)
    sh = df.drop_duplicates(["task", "criterion", "stratum"]).pivot_table(index=["task", "criterion"], columns="stratum", values=["item_share", "weight_share"], sort=False)
    print(sh.round(2).to_string())
    print(df.drop_duplicates(['task', 'criterion'])[['task', 'criterion', 'rho_w_c']].round(2).to_string(index=False))
    for (t, c), g in df.groupby(["task", "criterion"], sort=False):
        print(f"\n{t} / {c}")
        print(g.pivot_table(index="judge", columns="stratum", values="hca", sort=False)[STRATA].round(2).to_string())
