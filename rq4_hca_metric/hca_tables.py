"""
Every row of the three HCA tables in RQ4 (code summarization, commit messages, code readability):
HCA with an item-level bootstrap 95% CI (B=2000), and the discriminative power S of each panel.

  HCA  = sum_i w_i (D^rnd_i - D_i) / sum_i w_i (D^rnd_i - C_i),   w_i = max(0, D^rnd_i - C_i)
  S    = mean_i max(0, D^rnd_i - C_i) / mean_i C_i
Judge rating per item: one rating per item. A judge with several runs per item is represented by the
mean of its runs; on code summarization (1-5) and commit messages (0-4) this mean is rounded to the
scale, on readability the mean of the normalized scores is used as is.

Writes reports/hca_tables.csv and the paper tables tables/hca_{cs,commit,read}.tex.
Run from this folder:  python hca_tables.py [B]
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rq3_frontier_and_multiagent"))
import matched_gap_tables as M
import hca_by_stratum as R

B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000


def hca_ci(H, j, seed):
    C, Dr, W = R.parts(H); ok = np.where(~np.isnan(j))[0]; D = np.abs(H - np.nan_to_num(j)[:, None]).mean(1)
    point = R.hca(C, Dr, W, D, ok); rng = np.random.default_rng(seed)
    bs = np.array([R.hca(C, Dr, W, D, rng.choice(ok, len(ok))) for _ in range(B)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]); return point, lo, hi


def S(H):
    C, Dr, W = R.parts(H); return W.mean() / C.mean()


def cs_judges():
    """(tag, H, {judge: rating per item}) for the six code-summarization panels."""
    mini = {}
    for t, H, s, J in M.cs_panels():
        lang, cr = t["lang"], t["criterion"]
        b = pd.read_csv(M.T1 / "benchmarks" / f"CS-benchmark-{lang}.csv")
        d = pd.read_csv(M.T1 / "released_judges" / f"csdata4visualization_{lang.lower()}.csv")
        m = b[["target_id", "generated_by"]].merge(d, on=["target_id", "generated_by"], how="left"); assert len(m) == len(b)
        rel = {nm: pd.to_numeric(m[f"{col}_{cr}"], errors="coerce").to_numpy(float) for nm, col in
               (("GPT-4-turbo", "gpt-4-turbo"), ("GPT-3.5-turbo", "gpt-3.5-turbo"), ("CodeLlama-34B", "CodeLlama-34b-Instruct-hf"))}
        if lang not in mini:
            x = pd.DataFrame([json.loads(l) for l in open(M.T1 / "judge_scores_frontier" / "openai_gpt-5_4-mini" / lang / "scores.jsonl") if l.strip()])
            mini[lang] = x.sort_values("_row").reset_index(drop=True); assert list(mini[lang]["_row"]) == list(range(len(H)))
        rel["GPT-5.4-mini"] = pd.to_numeric(mini[lang][f"{cr}_llm"], errors="coerce").to_numpy(float)
        J = {"Claude Opus 4.8": J["Claude"], "Gemini 3.1 Pro": J["Gemini"], "GPT-5.5": J["GPT-5.5"], "CodeVisionary": J["CodeVisionary"], "SE-Jury": J["SE-Jury"]}
        yield dict(table="cs", panel=f"{lang} {cr}"), H, {k: np.clip(np.round(v), 1, 5) for k, v in {**rel, **J}.items()}


def commit_judges():
    hum = pd.read_csv(M.T2 / "data" / "CM-benchmark.csv"); dev = hum[hum.msg_type == "developer"].reset_index(drop=True)
    mini = pd.DataFrame([json.loads(l) for l in open(M.T2 / "judge_scores_frontier" / "openai_gpt-5_4-mini" / "scores.jsonl") if l.strip()])
    mini = mini[mini.msg_type == "developer"].copy(); mini["hash"] = mini["id"].str.rsplit("_", n=1).str[0]
    for t, H, s, J in M.commit_panels():
        cr = t["criterion"]; rel = {}
        for nm, f in (("GPT-4", "gpt-4-0613"), ("QwQ-32B", "QwQ-32B"), ("Llama-3.3-70B", "Llama-3.3-70B-Instruct"), ("Qwen2.5-72B", "Qwen2.5-72B-Instruct")):
            g = pd.read_csv(M.T2 / "judge_scores" / "RQ1_unified" / f"{f}:Few-shot+CoT+unified.csv")
            cols = [c for c in g.columns if ("What_v" if cr == "what" else "Why_v") in c]
            g["v"] = g[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
            rel[nm] = dev[["hash"]].merge(g[["hash", "v"]].drop_duplicates("hash"), on="hash", how="left")["v"].to_numpy(float)
        col = "What_llm" if cr == "what" else "Why_llm"
        rel["GPT-5.4-mini"] = dev[["hash"]].merge(mini.groupby("hash")[col].mean().reset_index(), on="hash", how="left")[col].to_numpy(float)
        J = {"Claude Opus 4.8": J["Claude"], "Gemini 3.1 Pro": J["Gemini"], "GPT-5.5": J["GPT-5.5"], "CodeVisionary": J["CodeVisionary"], "SE-Jury": J["SE-Jury"]}
        yield dict(table="commit", panel=cr), H, {k: np.clip(np.round(v), 0, 4) for k, v in {**rel, **J}.items()}


def readability_judges():
    tag, H, S_, J = R.readability_panel()
    sids = pd.read_csv(M.T3 / "data" / "coreeval_snippets" / "Scalabrino_java_Code.csv").snippet_id.astype(int).to_numpy(); acc = {}
    for ch in pd.read_csv(M.T3 / "judge_results" / "readability_results.csv", usecols=["dataset", "prompt_type", "snippet_id", "model_name", "normalized_score", "likert_category"], chunksize=300000, low_memory=False):
        ch = ch[(ch.dataset == "Scalabrino") & (ch.prompt_type == "ZSL") & (ch.likert_category != "invalid")].dropna(subset=["normalized_score"])
        for (mn, sn), g in ch.groupby(["model_name", "snippet_id"]):
            a = acc.setdefault(mn, {}).setdefault(int(sn), [0.0, 0]); a[0] += g.normalized_score.sum(); a[1] += len(g)
    NAME = {"CLAUDE": "Claude 3 Sonnet", "DEEPSEEK": "DeepSeek Chat", "GPT-4O": "GPT-4o", "MISTRAL": "Mistral Large", "GEMMA-LOCAL": "Gemma 7B",
            "FALCON-LOCAL": "Falcon3 7B", "DEEPSEEK-LOCAL": "DeepSeek 7B", "QWEN-LOCAL": "Qwen2.5 7B", "PHI-LOCAL": "Phi", "MISTRAL-LOCAL": "Mistral 7B"}
    rel = {NAME[m]: np.array([v[s][0] / v[s][1] if s in v else np.nan for s in sids]) for m, v in acc.items()}
    mi = pd.read_csv(M.T3 / "structured_methods" / "direct_gpt5.4mini" / "scores.csv"); mi = mi[(mi.code_type == "code") & (~mi.invalid.astype(bool))]
    per = mi.groupby("snippet_id").normalized_score.mean(); rel["GPT-5.4-mini"] = np.array([per.get(s, np.nan) for s in sids], float)
    J = {"Claude Opus 4.8": J["Claude"], "Gemini 3.1 Pro": J["Gemini"], "GPT-5.5": J["GPT-5.5"], "CodeVisionary": J["CodeVisionary"], "SE-Jury": J["SE-Jury"]}
    yield dict(table="readability", panel="Readability"), H, {**rel, **J}


# ------------------------------------------------------------------ paper tables (tab:hca_cs / tab:hca_commit / tab:hca_read)
CS_ROWS = ["GPT-4-turbo", "GPT-3.5-turbo", "CodeLlama-34B", "Claude Opus 4.8", "Gemini 3.1 Pro", "GPT-5.5"]
CM_ROWS = ["GPT-4", "QwQ-32B", "Llama-3.3-70B", "Qwen2.5-72B", "Claude Opus 4.8", "Gemini 3.1 Pro", "GPT-5.5"]
MA_ROWS = ["GPT-5.4-mini", "CodeVisionary", "SE-Jury"]          # multi-agent block, with its single base model
GREY = "\\rowcolor{gray!12}"


def _ci(x):
    return f"{x:.2f}".replace("0.", ".", 1) if x >= 0 else "-" + f"{-x:.2f}".replace("0.", ".", 1)


def _cell(r, bold):
    v = f"{r.hca:.3f}"; return (f"\\textbf{{{v}}}" if bold else v) + f" [{_ci(r.lo)},{_ci(r.hi)}]"


def _grid(df, table, panels, rows):
    g = df[df.table == table]; out = []
    best = {p: g[(g.panel == p) & g.judge.isin(rows)].sort_values("hca").judge.iloc[-1] for p in panels}   # best model-arm judge
    for block in (rows, MA_ROWS):
        for jn in block:
            out.append(f"    {jn} & " + " & ".join(_cell(g[(g.panel == p) & (g.judge == jn)].iloc[0], best[p] == jn) for p in panels) + " \\\\")
        out.append("    \\midrule")
    S = " & ".join(f"{g[(g.panel == p) & (g.judge == 'Discr. power S')].hca.iloc[0]:.2f}" for p in panels)
    out += [f"    {GREY}\\textit{{Discr.\\ power}} $S$ & {S} \\\\", f"    {GREY}\\textit{{Random}} & " + " & ".join(["$\\approx$0.00"] * len(panels)) + " \\\\"]
    return out


def write_tex(df, out):
    out.mkdir(exist_ok=True)
    P = ["Java CA", "Java Conciseness", "Java Fluency", "Python CA", "Python Conciseness", "Python Fluency"]
    L = ["\\begin{table*}[t]", "  \\centering", "  \\footnotesize", "  \\setlength{\\tabcolsep}{5pt}",
         "  \\caption{HCA with bootstrap 95\\% CIs on code summarization. \\textbf{Bold} marks the best model-arm judge per criterion and language.}",
         "  \\label{tab:hca_cs}", "  \\begin{adjustbox}{max width=\\textwidth}", "  \\begin{tabular}{lcccccc}", "    \\toprule",
         "    & \\multicolumn{3}{c}{\\textbf{Java}} & \\multicolumn{3}{c}{\\textbf{Python}} \\\\", "    \\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
         "    \\textbf{Judge} & \\textbf{Content Adeq.} & \\textbf{Conciseness} & \\textbf{Fluency} & \\textbf{Content Adeq.} & \\textbf{Conciseness} & \\textbf{Fluency} \\\\",
         "    \\midrule", f"    {GREY}\\textit{{Human reference}} & " + " & ".join(["1.000"] * 6) + " \\\\", "    \\midrule"]
    L += _grid(df, "cs", P, CS_ROWS) + ["    \\bottomrule", "  \\end{tabular}", "  \\end{adjustbox}", "\\end{table*}"]
    (out / "hca_cs.tex").write_text("\n".join(L) + "\n")
    L = ["\\begin{table}[t]", "  \\centering", "  \\footnotesize", "  \\setlength{\\tabcolsep}{11pt}",
         "  \\caption{HCA with bootstrap 95\\% CIs on commit message generation. \\textbf{Bold} marks the best model-arm judge per criterion.}",
         "  \\label{tab:hca_commit}", "  \\begin{adjustbox}{max width=\\columnwidth}", "  \\begin{tabular}{lcc}", "    \\toprule",
         "    \\textbf{Judge} & \\textbf{What} & \\textbf{Why} \\\\", "    \\midrule",
         f"    {GREY}\\textit{{Human reference}} & 1.000 & 1.000 \\\\", "    \\midrule"]
    L += _grid(df, "commit", ["what", "why"], CM_ROWS) + ["    \\bottomrule", "  \\end{tabular}", "  \\end{adjustbox}", "\\end{table}"]
    (out / "hca_commit.tex").write_text("\n".join(L) + "\n")
    g = df[df.table == "readability"]; r = lambda jn: g[g.judge == jn].iloc[0]
    c2 = lambda jn: f"{r(jn).hca:.2f} [{_ci(r(jn).lo)}, {_ci(r(jn).hi)}]"
    left = ["Claude 3 Sonnet", "DeepSeek Chat", "GPT-4o", "Mistral Large", "GPT-5.5", "Gemini 3.1 Pro", "Claude Opus 4.8"]
    right = ["Gemma 7B", "Falcon3 7B", "DeepSeek 7B", "Qwen2.5 7B", "Phi", "Mistral 7B"]
    L = ["\\begin{table}[t]", "  \\centering", "  \\footnotesize", "  \\caption{HCA with bootstrap 95\\% CIs on code readability.}",
         "  \\label{tab:hca_read}", "  \\begin{tabular}{lc@{\\hspace{0.8em}}lc}", "    \\toprule",
         "    \\textbf{Judge} & \\textbf{HCA [95\\% CI]} & \\textbf{Judge} & \\textbf{HCA [95\\% CI]} \\\\", "    \\midrule",
         f"    {GREY}\\textit{{Human reference}} & 1.000 & \\textit{{Random}} & $\\approx$0.00 \\\\",
         f"    {GREY}\\textit{{Discr.\\ power}} $S$ & {r('Discr. power S').hca:.2f} & & \\\\", "    \\midrule"]
    for i, a in enumerate(left):
        b = right[i] if i < len(right) else None
        L.append(f"    {a} & {c2(a)} & " + (f"{b} & {c2(b)}" if b else " & ") + " \\\\")
    L += ["    \\midrule", f"    GPT-5.4-mini & {c2('GPT-5.4-mini')} & & \\\\",
          f"    CodeVisionary & {c2('CodeVisionary')} & SE-Jury & {c2('SE-Jury')} \\\\",
          "    \\bottomrule", "  \\end{tabular}", "\\end{table}"]
    (out / "hca_read.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    rows = []; seed = 20271301
    for gen in (cs_judges, commit_judges, readability_judges):
        for tag, H, J in gen():
            rows.append(dict(**tag, judge="Discr. power S", hca=S(H), lo=np.nan, hi=np.nan))
            for jn, j in J.items():
                p, lo, hi = hca_ci(H, j, seed); seed += 1; rows.append(dict(**tag, judge=jn, hca=p, lo=lo, hi=hi))
    df = pd.DataFrame(rows); (HERE / "reports").mkdir(exist_ok=True); df.to_csv(HERE / "reports" / "hca_tables.csv", index=False)
    write_tex(df, HERE / "tables")
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
    print(df.round(3).to_string(index=False))
