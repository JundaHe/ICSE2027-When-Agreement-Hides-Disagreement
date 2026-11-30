"""
Matched-held-out-human comparison for code readability (Scalabrino, 9 raters, 124 snippets):
the alpha_ref / Delta_match columns of tab:readability_mistral and the readability
Delta_match values quoted in RQ3 (frontier + multi-agent judges).

Per MA-adjusted stratum (High MA>=5/9, Partial 3/9<=MA<5/9, Low MA<3/9) and for All:
  alpha_HH   ordinal Krippendorff alpha among the 9 raters
  alpha_HL   judge vs. the 9-rater median
  alpha_ref  every rater held out in turn vs. the median of the other 8, K pairs pooled
  D_raw   = alpha_HH  - alpha_HL      (negative = apparent judge advantage)
  D_match = alpha_ref - alpha_HL      (positive = the judge falls below a matched human)
Two-sided item-level bootstrap p (B=2000), Benjamini-Hochberg within each judge's table.
Human ratings use the exact key snippet_id -> Snippet<id>.

Writes reports/matched_human_readability.csv.  Run from this folder:  python matched_human_readability.py [B]
"""
import os, sys, json, numpy as np, pandas as pd, krippendorff
import warnings; warnings.filterwarnings("ignore")

B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(HERE), "task3_code_readability")
DATA = os.path.join(ROOT, "data")


def alpha(m):
    m = np.asarray(m, float)
    if m.shape[1] < 2 or np.all(m == m[0, 0]): return float("nan")
    try: return float(krippendorff.alpha(reliability_data=m, level_of_measurement="ordinal"))
    except Exception: return float("nan")


def per_rater(h, j):
    K = h.shape[1]
    a_hh = alpha(h.T); a_hl = alpha([j, np.median(h, axis=1)])
    left = np.concatenate([h[:, k] for k in range(K)])
    right = np.concatenate([np.median(np.delete(h, k, axis=1), axis=1) for k in range(K)])
    return a_hh, alpha([left, right]), a_hl


S = pd.read_csv(os.path.join(DATA, "scalabrino/scores.csv"))
SCOLS = list(S.columns[1:]); M = S.iloc[:, 1:].to_numpy(float)
ds = pd.read_csv(os.path.join(DATA, "coreeval_snippets", "Scalabrino_java_Code.csv"))
H = np.array([M[:, SCOLS.index(f"Snippet{int(s)}")] for s in ds.snippet_id])
assert np.allclose(H.mean(1), ds.mean_score.to_numpy())
sids = ds.snippet_id.astype(int).to_numpy()
med = np.median(H, axis=1); ma = (H == med[:, None]).sum(1) / 9
STRAT = {"All": np.ones(len(H), bool), "High": ma >= 5/9, "Partial": (ma >= 3/9) & (ma < 5/9), "Low": ma < 3/9}


def released(model):
    acc = {}
    for ch in pd.read_csv(os.path.join(ROOT, "judge_results", "readability_results.csv"),
                          usecols=["dataset", "prompt_type", "snippet_id", "model_name", "normalized_score", "likert_category"],
                          chunksize=300000, low_memory=False):
        ch = ch[(ch.dataset == "Scalabrino") & (ch.prompt_type == "ZSL") & (ch.model_name == model) & (ch.likert_category != "invalid")].dropna(subset=["normalized_score"])
        for s, g in ch.groupby("snippet_id"):
            a = acc.setdefault(int(s), [0.0, 0]); a[0] += g.normalized_score.sum(); a[1] += len(g)
    return np.array([acc[s][0] / acc[s][1] if s in acc else np.nan for s in sids])


def frontier(folder):
    sc = pd.DataFrame([json.loads(l) for l in open(os.path.join(ROOT, "judge_scores_frontier", folder, "scores.jsonl"))])
    per = sc.groupby("snippet_id")["normalized_score"].mean()
    return np.array([per.get(s, np.nan) for s in sids], float)


def method(folder):
    df = pd.read_csv(os.path.join(ROOT, "structured_methods", folder, "scores.csv"))
    df = df[df["code_type"] == "code"]
    if "invalid" in df.columns:
        df = df[~df["invalid"].astype(str).str.lower().isin(["true", "1"])]
    per = df.dropna(subset=["normalized_score"]).groupby("snippet_id")["normalized_score"].mean()
    return np.array([per.get(s, np.nan) for s in sids], float)


def bh(p):
    p = np.asarray(p); o = np.argsort(p); k = len(p)
    q = np.empty(k); q[o] = np.minimum.accumulate((p[o] * k / np.arange(1, k + 1))[::-1])[::-1]
    return np.minimum(q, 1)


JUDGES = [("Mistral Large (ZSL)", lambda: released("MISTRAL")),
          ("Claude Opus 4.8", lambda: frontier("anthropic_claude-opus-4_8")),
          ("Gemini 3.1 Pro", lambda: frontier("google_gemini-3_1-pro-preview")),
          ("GPT-5.5", lambda: frontier("openai_gpt-5_5")),
          ("CodeVisionary", lambda: method("codevisionary_fsas")),
          ("SE-Jury", lambda: method("se_jury"))]
rows = []; seed = 20270801
for name, load in JUDGES:
    J = load(); recs = []
    for st, mk in STRAT.items():
        mk = mk & ~np.isnan(J); h, j = H[mk], J[mk]; n = len(j)
        a_hh, a_ref, a_hl = per_rater(h, j)
        rng = np.random.default_rng(seed); seed += 1; raw, mat = [], []
        for _ in range(B):
            b = rng.integers(0, n, n); x_hh, x_ref, x_hl = per_rater(h[b], j[b])
            if np.isfinite(x_hh) and np.isfinite(x_hl): raw.append(x_hh - x_hl)
            if np.isfinite(x_ref) and np.isfinite(x_hl): mat.append(x_ref - x_hl)
        pv = lambda v: 1.0 if len(v) < 2 else min(1, 2 * min((np.array(v) >= 0).mean(), (np.array(v) <= 0).mean()))
        recs.append(dict(judge=name, stratum=st, n=n, a_hh=a_hh, a_ref=a_ref, a_hl=a_hl,
                         d_raw=a_hh - a_hl, d_match=a_ref - a_hl, p_raw=pv(raw), p_match=pv(mat)))
    q = bh([r["p_raw"] for r in recs] + [r["p_match"] for r in recs])
    for i, r in enumerate(recs): r["q_raw"], r["q_match"] = q[i], q[i + len(recs)]
    rows += recs
df = pd.DataFrame(rows)
os.makedirs(os.path.join(HERE, "reports"), exist_ok=True)
df.to_csv(os.path.join(HERE, "reports", "matched_human_readability.csv"), index=False)
pd.set_option("display.width", 200)
print(df.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
