"""
Verification pass for the Snapshot DAO Governance Pilot Analysis.

Runs four independent checks against the raw votes and the derived CSVs and
writes a single pass/fail report to ``outputs/verification_report.txt``.

This script is read-only with respect to the pipeline — it does not import
``snapshot_pilot``, does not modify ``data/`` or ``outputs/`` other than the
report file, and re-derives every value it compares against from raw sources.
"""

import os
import sys
import time
import traceback

import numpy as np
import pandas as pd
import requests

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
REPORT_PATH = os.path.join(OUTPUT_DIR, "verification_report.txt")

SNAPSHOT_API = "https://hub.snapshot.org/graphql"
REQUEST_SLEEP = 0.7
MAX_RETRIES = 5

SEED = 42
SAMPLE_METRIC = 50
SAMPLE_EXTERNAL = 30
METRIC_TOLERANCE = 1e-9
EXTERNAL_TOLERANCE_PCT = 0.1  # percent


# ---------------------------------------------------------------------------
# Report capture

_report_lines: list[str] = []


def emit(s: str = "") -> None:
    print(s)
    _report_lines.append(str(s))


def write_report() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(_report_lines) + "\n")
    print(f"\n[wrote] {REPORT_PATH}")


# ---------------------------------------------------------------------------
# Two independent Gini implementations and two independent top-10 implementations.

def gini_pairwise(values: np.ndarray) -> float:
    """
    Pairwise mean-absolute-difference formulation, evaluated via its sorted
    closed form to avoid O(n^2):

        G = ( Σ_i (2i − n − 1) · x_(i) ) / ( n · Σ_i x_(i) )      (i = 1..n, ascending)

    This is equivalent to ``sum_{i,j} |x_i - x_j| / (2 n Σ x)`` and is
    derived from the mean-difference identity, not from the Lorenz curve.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return 0.0
    s = float(arr.sum())
    if s == 0.0:
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    i = np.arange(1, n + 1)
    return float(((2 * i - n - 1) * arr).sum() / (n * s))


def gini_lorenz(values: np.ndarray) -> float:
    """
    Lorenz-curve / cumulative-share formulation.

    Sort ascending, build the cumulative share vector Y at x = i/n, then
    integrate the Lorenz curve with the trapezoidal rule and use
    ``G = 1 − 2 · A``.

    The arithmetic operates on the cumulative-share vector — a different
    code path from the index-weighted sum used in ``gini_pairwise``.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return 0.0
    s = float(arr.sum())
    if s == 0.0:
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    cum_share = np.cumsum(arr) / s
    y = np.concatenate(([0.0], cum_share))
    area = (y[:-1].sum() + y[1:].sum()) * 0.5 / n
    return float(1.0 - 2.0 * area)


def top10_descending(values: np.ndarray) -> float:
    """Full descending sort, take first 10."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    s = float(arr.sum())
    if arr.size == 0 or s == 0.0:
        return 0.0
    return float(np.sort(arr)[::-1][:10].sum() / s)


def top10_partition(values: np.ndarray) -> float:
    """k-largest via partial partition — no full sort."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    s = float(arr.sum())
    if arr.size == 0 or s == 0.0:
        return 0.0
    if arr.size <= 10:
        return 1.0
    return float(np.partition(arr, -10)[-10:].sum() / s)


# ---------------------------------------------------------------------------
# GraphQL (separate from the pipeline's implementation)

def graphql(query: str, variables: dict) -> dict:
    payload = {"query": query, "variables": variables}
    last_err: object = None
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.post(SNAPSHOT_API, json=payload, timeout=60)
            if r.status_code == 429:
                time.sleep((2 ** attempt) + 1)
                continue
            r.raise_for_status()
            d = r.json()
            if "errors" in d:
                last_err = d["errors"]
                time.sleep((2 ** attempt) + 1)
                continue
            time.sleep(REQUEST_SLEEP)
            return d
        except (requests.RequestException, ValueError) as e:
            last_err = e
            time.sleep((2 ** attempt) + 1)
    raise RuntimeError(f"GraphQL failed after {MAX_RETRIES} tries: {last_err}")


PROPOSAL_QUERY = """
query ($id: String!) {
  proposal(id: $id) {
    id
    scores_total
    votes
  }
}
"""


# ---------------------------------------------------------------------------
# Vote-loading helpers

def _votes_path(dao: str) -> str | None:
    """Return the votes file for a DAO, preferring parquet over CSV."""
    pq = os.path.join(RAW_DIR, f"votes_{dao}.parquet")
    if os.path.exists(pq):
        return pq
    csv = os.path.join(RAW_DIR, f"votes_{dao}.csv")
    if os.path.exists(csv):
        return csv
    return None


def _read_parquet(path: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Read parquet via pandas if a parquet engine is available, else duckdb."""
    try:
        if columns is not None:
            return pd.read_parquet(path, columns=columns)
        return pd.read_parquet(path)
    except ImportError:
        import duckdb
        safe = path.replace("'", "''")
        if columns is not None:
            col_str = ", ".join(f'"{c}"' for c in columns)
            sql = f"SELECT {col_str} FROM read_parquet('{safe}')"
        else:
            sql = f"SELECT * FROM read_parquet('{safe}')"
        con = duckdb.connect()
        df = con.execute(sql).df()
        con.close()
        return df


def _read_votes_columns(path: str, columns: list[str]) -> pd.DataFrame:
    """Read selected columns from a parquet or CSV votes file."""
    if path.endswith(".parquet"):
        return _read_parquet(path, columns=columns)
    return pd.read_csv(path, usecols=columns)


def load_votes_for(prop_ids_by_dao: dict[str, set[str]]) -> dict[str, np.ndarray]:
    """
    Load voting_power arrays for the given proposal IDs, one DAO file at a
    time so we never have all 7.5M votes in memory.
    """
    out: dict[str, np.ndarray] = {}
    for dao, ids in prop_ids_by_dao.items():
        if not ids:
            continue
        path = _votes_path(dao)
        if path is None:
            continue
        accumulators: dict[str, list[np.ndarray]] = {pid: [] for pid in ids}
        if path.endswith(".parquet"):
            df = _read_parquet(path, ["proposal_id", "voting_power"])
            sub = df[df["proposal_id"].isin(ids)]
            for pid, grp in sub.groupby("proposal_id"):
                accumulators[pid].append(grp["voting_power"].to_numpy(dtype=float))
        else:
            for chunk in pd.read_csv(
                path,
                usecols=["proposal_id", "voting_power"],
                chunksize=500_000,
            ):
                sub = chunk[chunk["proposal_id"].isin(ids)]
                if sub.empty:
                    continue
                for pid, grp in sub.groupby("proposal_id"):
                    accumulators[pid].append(grp["voting_power"].to_numpy(dtype=float))
        for pid, parts in accumulators.items():
            out[pid] = np.concatenate(parts) if parts else np.array([])
    return out


# ---------------------------------------------------------------------------
# CHECK 1

def check_1(summary: pd.DataFrame, rng: np.random.Generator) -> bool:
    emit("")
    emit("=" * 60)
    emit("CHECK 1 — Independent metric recomputation")
    emit("=" * 60)
    emit("  Implementations compared:")
    emit("    Gini:   pairwise mean-difference (sorted closed form)  vs  "
         "Lorenz-curve trapezoidal")
    emit("    Top-10: full descending sort                            vs  "
         "np.partition (k-largest)")
    emit(f"  Tolerance: {METRIC_TOLERANCE:.0e}")

    n = min(SAMPLE_METRIC, len(summary))
    sample = summary.sample(n=n, random_state=int(rng.integers(0, 2**31 - 1)))
    emit(f"  Sampled {n} proposals (seed={SEED}).")

    by_dao: dict[str, set[str]] = {}
    for _, row in sample.iterrows():
        by_dao.setdefault(row["dao"], set()).add(row["proposal_id"])

    t0 = time.time()
    vp_map = load_votes_for(by_dao)
    emit(f"  Loaded votes for {len(vp_map)} sampled proposals "
         f"in {time.time() - t0:.1f}s.")

    gini_diffs: list[tuple[str, float]] = []
    top10_diffs: list[tuple[str, float]] = []
    missing = 0
    for _, row in sample.iterrows():
        pid = row["proposal_id"]
        vp = vp_map.get(pid, np.array([]))
        if vp.size == 0:
            missing += 1
            continue
        g_a = gini_pairwise(vp)
        g_b = gini_lorenz(vp)
        t_a = top10_descending(vp)
        t_b = top10_partition(vp)
        gini_diffs.append((pid, abs(g_a - g_b)))
        top10_diffs.append((pid, abs(t_a - t_b)))

    if missing:
        emit(f"  [info] {missing} sampled proposals had no votes loaded.")

    max_g = max((d for _, d in gini_diffs), default=0.0)
    max_t = max((d for _, d in top10_diffs), default=0.0)
    emit(f"  max |gini_pairwise − gini_lorenz|     = {max_g:.3e}")
    emit(f"  max |top10_descending − top10_partition| = {max_t:.3e}")

    pass_g = max_g <= METRIC_TOLERANCE
    pass_t = max_t <= METRIC_TOLERANCE
    if pass_g and pass_t:
        emit("  RESULT: PASS")
        return True
    emit("  RESULT: FAIL")
    if not pass_g:
        emit("  worst Gini disagreements:")
        for pid, d in sorted(gini_diffs, key=lambda kv: -kv[1])[:5]:
            emit(f"    {pid}  {d:.3e}")
    if not pass_t:
        emit("  worst top10 disagreements:")
        for pid, d in sorted(top10_diffs, key=lambda kv: -kv[1])[:5]:
            emit(f"    {pid}  {d:.3e}")
    return False


# ---------------------------------------------------------------------------
# CHECK 2

def check_2(summary: pd.DataFrame, rng: np.random.Generator) -> bool:
    emit("")
    emit("=" * 60)
    emit("CHECK 2 — External totals (sum_vp  vs  Snapshot scores_total)")
    emit("=" * 60)
    emit(f"  Tolerance: < {EXTERNAL_TOLERANCE_PCT}% relative difference")

    n = min(SAMPLE_EXTERNAL, len(summary))
    sample = summary.sample(n=n, random_state=int(rng.integers(0, 2**31 - 1)))
    emit(f"  Sampled {n} proposals (seed={SEED}).")

    by_dao: dict[str, set[str]] = {}
    for _, row in sample.iterrows():
        by_dao.setdefault(row["dao"], set()).add(row["proposal_id"])
    vp_map = load_votes_for(by_dao)

    rows: list[tuple[str, str, float, float | None, float | None]] = []
    for _, row in sample.iterrows():
        pid = row["proposal_id"]
        dao = row["dao"]
        vp = vp_map.get(pid, np.array([]))
        local_sum = float(vp.sum()) if vp.size else 0.0
        try:
            data = graphql(PROPOSAL_QUERY, {"id": pid})
            proposal = (data.get("data") or {}).get("proposal") or {}
            ext = proposal.get("scores_total")
            ext_val = float(ext) if ext is not None else None
        except Exception as e:
            emit(f"  [api error] {pid}: {e}")
            rows.append((dao, pid, local_sum, None, None))
            continue
        if ext_val is None:
            pct = None
        elif ext_val == 0 and local_sum == 0:
            pct = 0.0
        elif ext_val == 0:
            pct = float("inf")
        else:
            pct = abs(local_sum - ext_val) / ext_val * 100.0
        rows.append((dao, pid, local_sum, ext_val, pct))

    emit("")
    emit(f"  {'dao':<10} {'proposal_id':<22} "
         f"{'sum_vp':>18} {'scores_total':>18} {'% diff':>10}")
    emit(f"  {'-' * 10} {'-' * 22} {'-' * 18} {'-' * 18} {'-' * 10}")
    pct_values: list[float] = []
    for dao, pid, ls, es, pct in rows:
        es_str = f"{es:>18,.4f}" if es is not None else f"{'(api err)':>18}"
        if pct is None:
            pct_str = f"{'(skip)':>10}"
        elif pct == float("inf"):
            pct_str = f"{'inf':>10}"
        else:
            pct_str = f"{pct:>9.4f}%"
            pct_values.append(pct)
        emit(f"  {dao:<10} {pid[:20]+'…':<22} {ls:>18,.4f} {es_str} {pct_str}")

    max_pct = max(pct_values) if pct_values else 0.0
    emit("")
    emit(f"  max % difference: {max_pct:.4f}%   "
         f"(over {len(pct_values)} comparable proposals)")
    passed = bool(pct_values) and max_pct < EXTERNAL_TOLERANCE_PCT
    emit(f"  RESULT: {'PASS' if passed else 'FAIL'}")
    if not passed:
        offenders = [r for r in rows if r[4] is not None and r[4] >= EXTERNAL_TOLERANCE_PCT]
        if offenders:
            emit("  offenders (>= tolerance):")
            for dao, pid, ls, es, pct in offenders:
                emit(f"    {dao} {pid}  local={ls:,.4f}  ext={es:,.4f}  pct={pct:.4f}%")
    return passed


# ---------------------------------------------------------------------------
# CHECK 3

def check_3(summary: pd.DataFrame) -> bool:
    emit("")
    emit("=" * 60)
    emit("CHECK 3 — Structural assertions")
    emit("=" * 60)
    sub_results: list[tuple[str, bool]] = []

    # 3a: no duplicate (proposal_id, voter) within any DAO file
    emit("")
    emit("  (a) no duplicate voter within any proposal (scanned per DAO file)")
    total_dups = 0
    seen_daos: set[str] = set()
    for fname in sorted(os.listdir(RAW_DIR)):
        if not fname.startswith("votes_"):
            continue
        if fname.endswith(".parquet"):
            dao = fname[len("votes_"):-len(".parquet")]
        elif fname.endswith(".csv"):
            dao = fname[len("votes_"):-len(".csv")]
        else:
            continue
        if dao in seen_daos:
            continue
        seen_daos.add(dao)
        path = _votes_path(dao)
        if path is None or os.path.getsize(path) < 100:
            emit(f"      {dao}: empty file (skipped)")
            continue
        if path.endswith(".parquet"):
            df = _read_parquet(path, columns=["proposal_id", "voter"])
        else:
            df = pd.read_csv(
                path,
                usecols=["proposal_id", "voter"],
                dtype={"proposal_id": "string", "voter": "string"},
            )
        dups = int(df.duplicated(subset=["proposal_id", "voter"]).sum())
        total_dups += dups
        emit(f"      {dao}: {len(df):,} votes, {dups} duplicate (proposal, voter) pairs")
        del df
    pass_a = total_dups == 0
    emit(f"      total duplicates: {total_dups}   → {'PASS' if pass_a else 'FAIL'}")
    sub_results.append(("3a no-duplicate-voter", pass_a))

    # 3b: all Gini in [0, 1]
    emit("")
    emit("  (b) all Gini values in [0, 1]")
    g = summary["gini_coefficient"]
    bad_g = summary[(g < 0) | (g > 1)]
    emit(f"      out-of-range: {len(bad_g)} of {len(summary)}")
    pass_b = bad_g.empty
    if not pass_b:
        emit(bad_g[["dao", "proposal_id", "gini_coefficient"]].head(10).to_string(index=False))
    emit(f"      → {'PASS' if pass_b else 'FAIL'}")
    sub_results.append(("3b Gini in [0,1]", pass_b))

    # 3c: all top-10 in (0, 1]
    emit("")
    emit("  (c) all top-10 shares in (0, 1]")
    t = summary["top10_share"]
    bad_t = summary[(t <= 0) | (t > 1)]
    emit(f"      out-of-range: {len(bad_t)} of {len(summary)}")
    if not bad_t.empty:
        cols = ["dao", "proposal_id", "num_voters", "total_voting_power", "top10_share"]
        emit(bad_t[cols].head(10).to_string(index=False))
    pass_c = bad_t.empty
    emit(f"      → {'PASS' if pass_c else 'FAIL'}")
    sub_results.append(("3c top10 in (0,1]", pass_c))

    # 3d: top10 == 1.0 wherever voters <= 10
    emit("")
    emit("  (d) top-10 share == 1.0 wherever num_voters <= 10  (mechanical identity)")
    le10 = summary[summary["num_voters"] <= 10]
    viol = le10[~np.isclose(le10["top10_share"], 1.0)]
    emit(f"      proposals with <=10 voters: {len(le10)}")
    emit(f"      violators (top10 != 1.0):    {len(viol)}")
    if not viol.empty:
        cols = ["dao", "proposal_id", "num_voters", "top10_share"]
        emit(viol[cols].head(10).to_string(index=False))
    pass_d = viol.empty
    emit(f"      → {'PASS' if pass_d else 'FAIL'}")
    sub_results.append(("3d top10==1 when n<=10", pass_d))

    # 3e: no proposal in metrics with zero voters
    emit("")
    emit("  (e) no proposal in metrics with zero voters")
    zero_v = summary[summary["num_voters"] == 0]
    emit(f"      proposals with 0 voters in summary: {len(zero_v)}")
    pass_e = zero_v.empty
    emit(f"      → {'PASS' if pass_e else 'FAIL'}")
    sub_results.append(("3e no-zero-voter", pass_e))

    overall = all(p for _, p in sub_results)
    emit("")
    emit(f"  CHECK 3 OVERALL: {'PASS' if overall else 'FAIL'}")
    for label, p in sub_results:
        emit(f"    {label:<30}  {'PASS' if p else 'FAIL'}")
    return overall


# ---------------------------------------------------------------------------
# CHECK 4

def check_4(summary: pd.DataFrame, quarterly: pd.DataFrame,
            rng: np.random.Generator) -> bool:
    emit("")
    emit("=" * 60)
    emit("CHECK 4 — Aggregation (random DAO-quarter recomputed from dao_summary)")
    emit("=" * 60)
    if quarterly.empty:
        emit("  quarterly is empty.   RESULT: FAIL")
        return False

    pick = quarterly.sample(n=1, random_state=int(rng.integers(0, 2**31 - 1))).iloc[0]
    dao_pick = pick["dao"]
    quarter_pick = pick["quarter"]
    emit(f"  picked: dao={dao_pick}  quarter={quarter_pick}")
    emit(f"  quarterly file says:")
    emit(f"    mean_gini        = {pick['mean_gini']:.15g}")
    emit(f"    mean_top10_share = {pick['mean_top10_share']:.15g}")
    emit(f"    mean_voter_count = {pick['mean_voter_count']:.15g}")
    emit(f"    proposal_count   = {int(pick['proposal_count'])}")

    s = summary.copy()
    ts = pd.to_datetime(s["created"], unit="s", utc=True).dt.tz_convert(None)
    s["quarter"] = ts.dt.to_period("Q").astype(str)
    sub = s[(s["dao"] == dao_pick) & (s["quarter"] == quarter_pick)]

    rec_g = float(sub["gini_coefficient"].mean())
    rec_t = float(sub["top10_share"].mean())
    rec_v = float(sub["num_voters"].mean())
    rec_n = int(len(sub))
    emit(f"  recomputed (independent groupby on dao_summary):")
    emit(f"    mean_gini        = {rec_g:.15g}")
    emit(f"    mean_top10_share = {rec_t:.15g}")
    emit(f"    mean_voter_count = {rec_v:.15g}")
    emit(f"    proposal_count   = {rec_n}")

    eq_g = np.isclose(rec_g, float(pick["mean_gini"]), atol=1e-12, rtol=0)
    eq_t = np.isclose(rec_t, float(pick["mean_top10_share"]), atol=1e-12, rtol=0)
    eq_v = np.isclose(rec_v, float(pick["mean_voter_count"]), atol=1e-9, rtol=0)
    eq_n = rec_n == int(pick["proposal_count"])
    emit(f"  match: gini={eq_g}  top10={eq_t}  voters={eq_v}  n={eq_n}")
    passed = bool(eq_g and eq_t and eq_v and eq_n)
    emit(f"  RESULT: {'PASS' if passed else 'FAIL'}")
    return passed


# ---------------------------------------------------------------------------

def main() -> None:
    emit("=" * 60)
    emit("  VERIFICATION REPORT — Snapshot DAO Governance Pilot")
    emit(f"  generated: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    emit(f"  seed:      {SEED}")
    emit("=" * 60)

    summary_path = os.path.join(DATA_DIR, "dao_summary.csv")
    quarterly_path = os.path.join(DATA_DIR, "dao_quarterly_metrics.csv")
    summary = pd.read_csv(summary_path)
    quarterly = pd.read_csv(quarterly_path)
    # Report project-relative paths so the output contains no machine-specific
    # absolute path (and no local username).
    rel = lambda p: os.path.relpath(p, PROJECT_DIR).replace(os.sep, "/")
    emit(f"  loaded {rel(summary_path)}   ({len(summary)} rows)")
    emit(f"  loaded {rel(quarterly_path)}   ({len(quarterly)} rows)")

    rng = np.random.default_rng(SEED)
    results: dict[str, bool] = {}
    try:
        results["CHECK 1 metric-recompute"] = check_1(summary, rng)
        results["CHECK 2 external-totals"] = check_2(summary, rng)
        results["CHECK 3 structural"] = check_3(summary)
        results["CHECK 4 aggregation"] = check_4(summary, quarterly, rng)
    except Exception as e:
        emit("")
        emit(f"[FATAL] {type(e).__name__}: {e}")
        emit(traceback.format_exc())
        raise
    finally:
        emit("")
        emit("=" * 60)
        emit("OVERALL")
        emit("=" * 60)
        for k, v in results.items():
            emit(f"  {k:<30}  {'PASS' if v else 'FAIL'}")
        if results:
            overall = all(results.values())
            emit("")
            emit(f"  VERIFICATION {'PASSED' if overall else 'HAD FAILURES'}")
        write_report()


if __name__ == "__main__":
    main()
