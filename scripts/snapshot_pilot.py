"""
Snapshot DAO Governance Pilot Analysis
======================================
Fetches the complete history of closed proposals for each DAO from Snapshot's
GraphQL API, paginates all individual votes per proposal, persists the raw
data, then computes governance concentration metrics (Gini coefficient,
top-10 voter share) per proposal and aggregated per DAO per calendar quarter.

Usage:
    python scripts/snapshot_pilot.py               # full fetch + compute
    python scripts/snapshot_pilot.py --use-cache   # recompute from saved raw

Author: DAO Governance Research Project
"""

import argparse
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SNAPSHOT_API = "https://hub.snapshot.org/graphql"

DAOS = {
    "ENS": "ens.eth",
    "Gitcoin": "gitcoindao.eth",
    "Uniswap": "uniswapgovernance.eth",
    "Aave": "aavedao.eth",
    "Arbitrum": "arbitrumfoundation.eth",
    "Optimism": "opcollective.eth",
    "Lido": "lido-snapshot.eth",
}

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")

RAW_DIR = os.path.join(DATA_DIR, "raw")

REQUEST_SLEEP = 0.7
MAX_RETRIES = 10
BACKOFF_CAP_SECONDS = 60
PAGE_SIZE = 1000


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

def request(query: str, variables: dict | None = None) -> dict:
    """
    Send a GraphQL query to Snapshot with rate limiting and retry.

    Sleeps REQUEST_SLEEP after every successful call so consecutive callers
    automatically respect the rate limit. Retries up to MAX_RETRIES times
    with exponential backoff on HTTP 429, network errors, JSON errors, and
    GraphQL-level errors.
    """
    payload = {"query": query, "variables": variables or {}}
    last_err: object = None
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.post(SNAPSHOT_API, json=payload, timeout=60)
            if r.status_code == 429:
                wait = min((2 ** attempt) + 1, BACKOFF_CAP_SECONDS)
                print(f"    [429] rate-limited, sleeping {wait}s "
                      f"(attempt {attempt + 1}/{MAX_RETRIES})")
                time.sleep(wait)
                continue
            r.raise_for_status()
            data = r.json()
            if "errors" in data:
                last_err = data["errors"]
                wait = min((2 ** attempt) + 1, BACKOFF_CAP_SECONDS)
                print(f"    [graphql-error] {data['errors']}; "
                      f"retrying in {wait}s (attempt {attempt + 1}/{MAX_RETRIES})")
                time.sleep(wait)
                continue
            time.sleep(REQUEST_SLEEP)
            return data
        except (requests.RequestException, ValueError) as e:
            last_err = e
            wait = min((2 ** attempt) + 1, BACKOFF_CAP_SECONDS)
            print(f"    [error] {e}; retrying in {wait}s "
                  f"(attempt {attempt + 1}/{MAX_RETRIES})")
            time.sleep(wait)
    raise RuntimeError(
        f"GraphQL request failed after {MAX_RETRIES} attempts: {last_err}"
    )


# ---------------------------------------------------------------------------
# Fetch
# ---------------------------------------------------------------------------

PROPOSALS_QUERY = """
query ($space: String!, $cursor: Int!) {
  proposals(
    first: 1000
    where: { space: $space, state: "closed", created_gte: $cursor }
    orderBy: "created"
    orderDirection: asc
  ) {
    id
    title
    votes
    created
    end
    space { id name }
  }
}
"""

VOTES_QUERY = """
query ($proposal: String!, $cursor: Int!) {
  votes(
    first: 1000
    where: { proposal: $proposal, created_gte: $cursor }
    orderBy: "created"
    orderDirection: asc
  ) {
    id
    voter
    vp
    choice
    created
  }
}
"""


def fetch_all_proposals(dao_name: str, space_id: str) -> list[dict]:
    """
    Cursor-paginate every closed proposal for a space (ascending by created).
    Uses `created_gte` with the last `created` as cursor and de-duplicates by
    proposal id so records on the page boundary are not lost.
    """
    all_proposals: list[dict] = []
    seen_ids: set[str] = set()
    cursor = 0
    while True:
        data = request(PROPOSALS_QUERY, {"space": space_id, "cursor": cursor})
        page = data.get("data", {}).get("proposals", []) or []
        if not page:
            break
        new = 0
        for p in page:
            if p["id"] in seen_ids:
                continue
            seen_ids.add(p["id"])
            all_proposals.append(p)
            new += 1
        last_created = page[-1]["created"]
        print(f"    [{dao_name}] proposals fetched: {len(all_proposals)} "
              f"(+{new} new, last created={last_created})")
        if len(page) < PAGE_SIZE:
            break
        if new == 0:
            # Page was 1000 duplicates — boundary case, stop to avoid loop.
            break
        cursor = last_created
    return all_proposals


def fetch_all_votes(dao_name: str, proposal_id: str) -> list[dict]:
    """
    Cursor-paginate every vote for a proposal (ascending by created).
    Uses `created_gte` and de-duplicates by both vote id and voter address.
    """
    all_votes: list[dict] = []
    seen_vote_ids: set[str] = set()
    seen_voters: set[str] = set()
    cursor = 0
    while True:
        data = request(VOTES_QUERY, {"proposal": proposal_id, "cursor": cursor})
        page = data.get("data", {}).get("votes", []) or []
        if not page:
            break
        new = 0
        for v in page:
            vid = v.get("id")
            if vid and vid in seen_vote_ids:
                continue
            if v["voter"] in seen_voters:
                continue
            if vid:
                seen_vote_ids.add(vid)
            seen_voters.add(v["voter"])
            all_votes.append(v)
            new += 1
        last_created = page[-1]["created"]
        print(f"    [{dao_name}] proposal {proposal_id[:10]}… "
              f"votes fetched: {len(all_votes)} (+{new} new, "
              f"last created={last_created})")
        if len(page) < PAGE_SIZE:
            break
        if new == 0:
            break
        cursor = last_created
    return all_votes


def _partial_paths(dao_name: str) -> tuple[str, str]:
    """Append-only CSV checkpoints for an in-progress DAO fetch."""
    safe = dao_name.replace(os.sep, "_").replace(" ", "_")
    return (
        os.path.join(RAW_DIR, f"proposals_{safe}.partial.csv"),
        os.path.join(RAW_DIR, f"votes_{safe}.partial.csv"),
    )


def _append_partial(
    dao_name: str, prop_row: dict, vote_rows_for_prop: list[dict]
) -> None:
    """Append one completed proposal (and its votes) to the partial CSVs."""
    os.makedirs(RAW_DIR, exist_ok=True)
    p_path, v_path = _partial_paths(dao_name)
    p_header = not os.path.exists(p_path)
    pd.DataFrame([prop_row]).to_csv(p_path, mode="a", header=p_header, index=False)
    if vote_rows_for_prop:
        v_header = not os.path.exists(v_path)
        pd.DataFrame(vote_rows_for_prop).to_csv(
            v_path, mode="a", header=v_header, index=False
        )


def _load_partial(dao_name: str) -> tuple[list[dict], list[dict], set[str]]:
    """Load already-completed proposals/votes from partial CSVs, if any."""
    p_path, v_path = _partial_paths(dao_name)
    if not os.path.exists(p_path):
        return [], [], set()
    p_df = pd.read_csv(p_path)
    v_df = pd.read_csv(v_path) if os.path.exists(v_path) else pd.DataFrame()
    proposal_rows = p_df.to_dict("records") if not p_df.empty else []
    vote_rows = v_df.to_dict("records") if not v_df.empty else []
    done_ids = {str(pid) for pid in p_df["proposal_id"]} if not p_df.empty else set()
    return proposal_rows, vote_rows, done_ids


def _clear_partial(dao_name: str) -> None:
    for path in _partial_paths(dao_name):
        if os.path.exists(path):
            os.remove(path)


def _fetch_dao(dao_name: str, space_id: str) -> tuple[list[dict], list[dict]]:
    """
    Fetch every closed proposal and every vote for a single DAO.
    Resumable: after each proposal's votes finish, the row and its votes
    are appended to partial CSV checkpoints under data/raw/. On restart,
    proposals already present in the partial are skipped (we re-fetch only
    the cheap proposals list, never their expensive vote sets).
    """
    proposal_rows, vote_rows, done_ids = _load_partial(dao_name)
    if done_ids:
        print(f"  [resume] partial cache: {len(done_ids)} proposals already "
              f"saved ({len(vote_rows)} votes); skipping their vote fetch")

    proposals = fetch_all_proposals(dao_name, space_id)
    print(f"  total proposals for {dao_name}: {len(proposals)}")
    for i, prop in enumerate(proposals, 1):
        prop_id = prop["id"]
        if prop_id in done_ids:
            continue
        title = (prop.get("title") or "")[:200]
        print(f"  [{dao_name} {i}/{len(proposals)}] "
              f"proposal {prop_id[:10]}… ({title[:60]})")
        votes = fetch_all_votes(dao_name, prop_id)
        prop_row = {
            "dao": dao_name,
            "space_id": space_id,
            "proposal_id": prop_id,
            "proposal_title": prop.get("title") or "",
            "created": int(prop["created"]),
            "end": int(prop["end"]) if prop.get("end") is not None else None,
            "reported_votes": int(prop.get("votes") or 0),
        }
        new_votes: list[dict] = []
        for v in votes:
            row = {
                "dao": dao_name,
                "space_id": space_id,
                "proposal_id": prop_id,
                "voter": v["voter"],
                "voting_power": float(v["vp"]) if v.get("vp") is not None else 0.0,
                "choice": str(v.get("choice")) if v.get("choice") is not None else "",
                "vote_timestamp": int(v["created"]),
            }
            new_votes.append(row)
        proposal_rows.append(prop_row)
        vote_rows.extend(new_votes)
        _append_partial(dao_name, prop_row, new_votes)
    return proposal_rows, vote_rows


def fetch_all(daos: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each DAO, either load its cached raw file (if complete) or fetch and
    persist it. Concatenates per-DAO results into the final dataframes.
    A crash mid-DAO costs only that DAO; completed DAOs are kept on disk and
    skipped on restart.
    """
    proposal_dfs: list[pd.DataFrame] = []
    vote_dfs: list[pd.DataFrame] = []
    for dao_name, space_id in daos.items():
        if dao_raw_exists(dao_name):
            print(f"\n--- {dao_name} ({space_id}) [cached, skipping fetch] ---")
            p_df, v_df = load_dao_raw(dao_name)
            print(f"  loaded {len(p_df)} proposals, {len(v_df)} votes from cache")
        else:
            print(f"\n--- {dao_name} ({space_id}) ---")
            proposal_rows, vote_rows = _fetch_dao(dao_name, space_id)
            p_df = pd.DataFrame(proposal_rows)
            v_df = pd.DataFrame(vote_rows)
            save_dao_raw(dao_name, p_df, v_df)
            _clear_partial(dao_name)
        proposal_dfs.append(p_df)
        vote_dfs.append(v_df)

    if proposal_dfs:
        proposals_df = pd.concat(proposal_dfs, ignore_index=True)
    else:
        proposals_df = pd.DataFrame()
    if vote_dfs:
        votes_df = pd.concat(vote_dfs, ignore_index=True)
    else:
        votes_df = pd.DataFrame()
    return proposals_df, votes_df


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def _csv_path(parquet_path: str) -> str:
    return parquet_path.rsplit(".", 1)[0] + ".csv"


def _dao_paths(dao_name: str) -> tuple[str, str]:
    safe = dao_name.replace(os.sep, "_").replace(" ", "_")
    return (
        os.path.join(RAW_DIR, f"proposals_{safe}.parquet"),
        os.path.join(RAW_DIR, f"votes_{safe}.parquet"),
    )


def dao_raw_exists(dao_name: str) -> bool:
    """A DAO's raw data is complete iff both its proposals and votes files exist."""
    p_path, v_path = _dao_paths(dao_name)
    if os.path.exists(p_path) and os.path.exists(v_path):
        return True
    if os.path.exists(_csv_path(p_path)) and os.path.exists(_csv_path(v_path)):
        return True
    return False


def _write_parquet(df: pd.DataFrame, path: str) -> None:
    """
    Atomically write a DataFrame to parquet. Prefers the pandas pyarrow /
    fastparquet path; falls back to duckdb (which has prebuilt wheels on
    Windows ARM64 where pyarrow does not).
    """
    tmp = path + ".tmp"
    try:
        df.to_parquet(tmp, index=False)
    except (ImportError, ValueError):
        import duckdb
        safe = tmp.replace("'", "''")
        con = duckdb.connect()
        con.register("_df", df)
        con.execute(f"COPY _df TO '{safe}' (FORMAT PARQUET, COMPRESSION zstd)")
        con.close()
    os.replace(tmp, path)


def _read_parquet(path: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Read a parquet file. Falls back to duckdb when pandas has no parquet engine."""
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


def save_dao_raw(
    dao_name: str, proposals_df: pd.DataFrame, votes_df: pd.DataFrame
) -> None:
    """Atomically persist one DAO's raw data (write tmp + rename)."""
    os.makedirs(RAW_DIR, exist_ok=True)
    p_path, v_path = _dao_paths(dao_name)
    try:
        _write_parquet(proposals_df, p_path)
        _write_parquet(votes_df, v_path)
        print(f"  [saved] {p_path} ({len(proposals_df)} proposals), "
              f"{v_path} ({len(votes_df)} votes)")
    except Exception as e:
        p_csv, v_csv = _csv_path(p_path), _csv_path(v_path)
        p_tmp, v_tmp = p_csv + ".tmp", v_csv + ".tmp"
        proposals_df.to_csv(p_tmp, index=False)
        votes_df.to_csv(v_tmp, index=False)
        os.replace(p_tmp, p_csv)
        os.replace(v_tmp, v_csv)
        print(f"  [warn] parquet write failed ({e}); saved CSV: "
              f"{p_csv} ({len(proposals_df)}), {v_csv} ({len(votes_df)})")


def load_dao_raw(dao_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    p_path, v_path = _dao_paths(dao_name)
    if os.path.exists(p_path) and os.path.exists(v_path):
        return _read_parquet(p_path), _read_parquet(v_path)
    p_csv, v_csv = _csv_path(p_path), _csv_path(v_path)
    if os.path.exists(p_csv) and os.path.exists(v_csv):
        return pd.read_csv(p_csv), pd.read_csv(v_csv)
    raise FileNotFoundError(f"No cached raw data for DAO '{dao_name}' in {RAW_DIR}")


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and concatenate per-DAO raw files for every DAO that has them."""
    p_dfs: list[pd.DataFrame] = []
    v_dfs: list[pd.DataFrame] = []
    found: list[str] = []
    missing: list[str] = []
    for dao_name in DAOS:
        try:
            p_df, v_df = load_dao_raw(dao_name)
        except FileNotFoundError:
            missing.append(dao_name)
            continue
        p_dfs.append(p_df)
        v_dfs.append(v_df)
        found.append(dao_name)
    if not p_dfs:
        raise FileNotFoundError(
            f"No cached raw data found in {RAW_DIR}. Run without --use-cache first."
        )
    print(f"  loaded cache for: {', '.join(found)}")
    if missing:
        print(f"  (no cache for: {', '.join(missing)})")
    return (
        pd.concat(p_dfs, ignore_index=True),
        pd.concat(v_dfs, ignore_index=True),
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def gini_coefficient(values) -> float:
    """Gini for a non-negative array; 0 = equal, 1 = fully concentrated."""
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0 or arr.sum() == 0:
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * arr) - (n + 1) * np.sum(arr)) / (n * np.sum(arr))


def top_k_share(values, k: int = 10) -> float:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0 or arr.sum() == 0:
        return 0.0
    return np.sort(arr)[::-1][:k].sum() / arr.sum()


def compute_metrics(
    proposals_df: pd.DataFrame, votes_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Returns (summary_df, raw_export_df, quarterly_df).
    - summary_df: per-proposal metrics (backward-compatible columns + `created`)
    - raw_export_df: per-vote dataframe matching the legacy CSV schema
    - quarterly_df: tidy per-DAO per-quarter aggregates
    """
    if proposals_df.empty:
        empty_summary = pd.DataFrame(columns=[
            "dao", "space_id", "proposal_id", "proposal_title", "created",
            "num_voters", "total_voting_power", "gini_coefficient", "top10_share",
        ])
        empty_raw = pd.DataFrame(columns=[
            "dao", "space_id", "proposal_id", "proposal_title",
            "voter", "voting_power", "choice", "vote_timestamp",
        ])
        empty_quarterly = pd.DataFrame(columns=[
            "dao", "quarter", "mean_gini", "mean_top10_share",
            "mean_voter_count", "proposal_count",
        ])
        return empty_summary, empty_raw, empty_quarterly

    proposals_lookup = proposals_df.drop_duplicates("proposal_id").set_index("proposal_id")

    summary_rows: list[dict] = []
    if not votes_df.empty:
        for prop_id, prop_votes in votes_df.groupby("proposal_id"):
            if prop_id not in proposals_lookup.index:
                continue
            prop = proposals_lookup.loc[prop_id]
            vp = prop_votes["voting_power"].dropna().astype(float).values
            title = (prop["proposal_title"] or "")[:80]
            summary_rows.append({
                "dao": prop["dao"],
                "space_id": prop["space_id"],
                "proposal_id": prop_id,
                "proposal_title": title,
                "created": int(prop["created"]),
                "num_voters": int(vp.size),
                "total_voting_power": round(float(vp.sum()), 2),
                "gini_coefficient": round(gini_coefficient(vp), 4),
                "top10_share": round(top_k_share(vp, 10), 4),
            })
    summary_df = pd.DataFrame(summary_rows)

    titles_short = proposals_df[["proposal_id", "proposal_title"]].copy()
    titles_short["proposal_title"] = (
        titles_short["proposal_title"].fillna("").astype(str).str.slice(0, 80)
    )
    raw_export = votes_df.merge(titles_short, on="proposal_id", how="left")
    raw_export = raw_export.reindex(columns=[
        "dao", "space_id", "proposal_id", "proposal_title",
        "voter", "voting_power", "choice", "vote_timestamp",
    ])

    if summary_df.empty:
        quarterly_df = pd.DataFrame(columns=[
            "dao", "quarter", "mean_gini", "mean_top10_share",
            "mean_voter_count", "proposal_count",
        ])
    else:
        ts = pd.to_datetime(summary_df["created"], unit="s", utc=True).dt.tz_convert(None)
        summary_df = summary_df.assign(quarter=ts.dt.to_period("Q").astype(str))
        quarterly_df = (
            summary_df.groupby(["dao", "quarter"], as_index=False)
            .agg(
                mean_gini=("gini_coefficient", "mean"),
                mean_top10_share=("top10_share", "mean"),
                mean_voter_count=("num_voters", "mean"),
                proposal_count=("proposal_id", "count"),
            )
            .sort_values(["dao", "quarter"])
            .reset_index(drop=True)
        )
        summary_df = summary_df.drop(columns=["quarter"])

    return summary_df, raw_export, quarterly_df


# ---------------------------------------------------------------------------
# Integrity
# ---------------------------------------------------------------------------

def integrity_checks(proposals_df: pd.DataFrame, votes_df: pd.DataFrame) -> None:
    lines: list[str] = []

    def emit(s: str = "") -> None:
        print(s)
        lines.append(s)

    emit("=" * 60)
    emit("  Integrity checks")
    emit("=" * 60)

    if proposals_df.empty:
        emit("  no proposals fetched — skipping")
    else:
        emit("")
        emit("(a) Proposals per DAO:")
        emit(proposals_df.groupby("dao").size().rename("n_proposals").to_string())

        if votes_df.empty:
            fetched_counts = pd.Series(dtype=int, name="fetched_votes")
        else:
            fetched_counts = (
                votes_df.groupby("proposal_id").size().rename("fetched_votes")
            )

        merged = proposals_df.merge(
            fetched_counts, left_on="proposal_id", right_index=True, how="left"
        )
        merged["fetched_votes"] = merged["fetched_votes"].fillna(0).astype(int)

        suspect = merged[merged["fetched_votes"] == 1000]
        emit("")
        emit(f"(b) Proposals with exactly 1000 fetched votes "
             f"(possible truncation): {len(suspect)}")
        if not suspect.empty:
            cols = ["dao", "proposal_id", "proposal_title", "reported_votes"]
            emit(suspect[cols].to_string(index=False))

        merged["mismatch"] = merged["fetched_votes"] != merged["reported_votes"]
        mism = merged[merged["mismatch"]]
        emit("")
        emit(f"(c) Proposals where fetched count != reported count: "
             f"{len(mism)} / {len(merged)}")
        if not mism.empty:
            cols = ["dao", "proposal_id", "fetched_votes", "reported_votes"]
            head = mism[cols].head(50)
            emit(head.to_string(index=False))
            if len(mism) > len(head):
                emit(f"... ({len(mism) - len(head)} more mismatches not shown)")

        zero = merged[merged["fetched_votes"] == 0]
        emit("")
        emit(f"(d) Proposals with zero fetched votes (excluded from metrics): "
             f"{len(zero)}")
        if not zero.empty:
            cols = ["dao", "proposal_id", "proposal_title", "reported_votes"]
            emit(zero[cols].to_string(index=False))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    report_path = os.path.join(OUTPUT_DIR, "integrity_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nIntegrity report saved to {report_path}")


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_outputs(
    summary_df: pd.DataFrame,
    raw_export: pd.DataFrame,
    quarterly_df: pd.DataFrame,
) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    raw_path = os.path.join(DATA_DIR, "dao_governance_data.parquet")
    summary_path = os.path.join(DATA_DIR, "dao_summary.csv")
    quarterly_path = os.path.join(DATA_DIR, "dao_quarterly_metrics.csv")

    # Remove any stale uncompressed CSV from earlier runs.
    legacy_csv = os.path.join(DATA_DIR, "dao_governance_data.csv")
    if os.path.exists(legacy_csv):
        os.remove(legacy_csv)
        print(f"  [cleanup] removed legacy {legacy_csv}")

    _write_parquet(raw_export, raw_path)
    summary_df.to_csv(summary_path, index=False)
    quarterly_df.to_csv(quarterly_path, index=False)
    print("\nDerived outputs written:")
    print(f"  {raw_path}  ({len(raw_export)} rows)")
    print(f"  {summary_path}  ({len(summary_df)} rows)")
    print(f"  {quarterly_path}  ({len(quarterly_df)} rows)")


def build_chart(summary_df: pd.DataFrame) -> None:
    if summary_df.empty:
        print("No data to plot.")
        return

    order = [name for name in DAOS.keys() if name in summary_df["dao"].values]
    agg = summary_df.groupby("dao").agg(
        avg_gini=("gini_coefficient", "mean"),
        avg_top10=("top10_share", "mean"),
        avg_voters=("num_voters", "mean"),
    ).reindex(order)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].barh(agg.index, agg["avg_gini"], color="#4C72B0")
    axes[0].set_xlabel("Gini Coefficient (0 = equal, 1 = concentrated)")
    axes[0].set_title("Voting Power Inequality")
    axes[0].set_xlim(0, 1)

    axes[1].barh(agg.index, agg["avg_top10"] * 100, color="#DD8452")
    axes[1].set_xlabel("Top-10 Voter Share (%)")
    axes[1].set_title("Top-10 Concentration")
    axes[1].set_xlim(0, 100)

    axes[2].barh(agg.index, agg["avg_voters"], color="#55A868")
    axes[2].set_xlabel("Average Voters per Proposal")
    axes[2].set_title("Voter Participation")

    fig.suptitle("DAO Governance Pilot – Snapshot Data", fontsize=14, y=1.02)
    fig.tight_layout()
    chart_path = os.path.join(OUTPUT_DIR, "dao_governance_pilot.png")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    print(f"\nChart saved to {chart_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Snapshot DAO governance analysis (full history)"
    )
    parser.add_argument(
        "--use-cache", action="store_true",
        help="Skip fetching; recompute metrics from previously saved raw data.",
    )
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  Snapshot DAO Governance Pilot Analysis")
    print("=" * 60)

    if args.use_cache:
        print("\n--use-cache: loading raw data from disk")
        proposals_df, votes_df = load_raw()
        print(f"  loaded {len(proposals_df)} proposals, {len(votes_df)} votes")
    else:
        proposals_df, votes_df = fetch_all(DAOS)

    integrity_checks(proposals_df, votes_df)

    summary_df, raw_export, quarterly_df = compute_metrics(proposals_df, votes_df)
    write_outputs(summary_df, raw_export, quarterly_df)

    print("\n" + "=" * 60)
    print("  Per-DAO mean metrics")
    print("=" * 60)
    if summary_df.empty:
        print("  (no per-proposal metrics)")
    else:
        per_dao = summary_df.groupby("dao").agg(
            mean_gini=("gini_coefficient", "mean"),
            mean_top10=("top10_share", "mean"),
            mean_voters=("num_voters", "mean"),
            n_proposals=("proposal_id", "count"),
        )
        print(per_dao.to_string())

    build_chart(summary_df)
    print("\nDone!")


if __name__ == "__main__":
    main()
