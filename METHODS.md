# Methods

This document describes the data collection and analysis pipeline implemented
in [`scripts/snapshot_pilot.py`](scripts/snapshot_pilot.py) and
[`scripts/institutional_analysis.py`](scripts/institutional_analysis.py).
Every parameter and rule below is stated as it is actually applied in code.

## Data collection date

**Fetched:** `2026-06-10` through `2026-06-11` (UTC) — six DAOs collected on
2026-06-10, Aave added on 2026-06-11 after correcting the space id from the
deprecated `aave.eth` to the canonical `aavedao.eth`.

Snapshot exposes a live API; results will differ for any later fetch as new
proposals and votes are added.

## Data source

- **API:** Snapshot Hub GraphQL endpoint
- **URL:** `https://hub.snapshot.org/graphql`
- No other data sources are used. The `data/institutional_conditions.csv` file
  used by [`scripts/institutional_analysis.py`](scripts/institutional_analysis.py)
  is hand-curated and not part of the Snapshot fetch.

## DAO spaces queried

| Name | Snapshot space id |
|---|---|
| ENS | `ens.eth` |
| Gitcoin | `gitcoindao.eth` |
| Uniswap | `uniswapgovernance.eth` |
| Aave | `aavedao.eth` |
| Arbitrum | `arbitrumfoundation.eth` |
| Optimism | `opcollective.eth` |
| Lido | `lido-snapshot.eth` |

These are the seven entries in the `DAOS` constant in
[`scripts/snapshot_pilot.py`](scripts/snapshot_pilot.py).

## Inclusion criteria

The code applies exactly these filters:

- **Proposals:** `state == "closed"`. No minimum vote count, no minimum proposal
  count per DAO. Every closed proposal returned by the API is kept.
- **Votes:** every vote returned by the API for each included proposal. The
  `vp` (voting power) field is retained on every vote. Votes are
  de-duplicated by vote `id` and by `voter` address (see pagination below).

## Pagination

Both proposals and votes use **cursor pagination on `created` (ascending)** —
not offset pagination.

- Page size: `first: 1000` (the API maximum).
- Cursor: `where: { ..., created_gte: $cursor }`, where `$cursor` is the
  `created` timestamp of the last record of the previous page. For the first
  page, `$cursor = 0`.
- Ordering: `orderBy: "created", orderDirection: asc`.
- **De-duplication across pages:** because `created_gte` is inclusive, the
  last record of each page typically reappears on the next page. The loop
  filters duplicates by record id — proposal `id` for proposals; vote `id`
  *and* `voter` for votes (vote id is the primary key; voter dedup is
  defensive, since Snapshot allows at most one vote per voter per proposal).
- **Termination:** the loop exits when the API returns fewer than 1000
  records, or when a full page contributes zero new records after dedup
  (boundary safety against an infinite loop when more than 1000 records
  share the same `created` value).

**Why `skip` is not used:** Snapshot caps the `skip` parameter at 5000.
Any DAO with more than 5000 proposals, or any proposal with more than 5000
votes, would be silently truncated under offset pagination. Cursor pagination
on `created` has no such cap.

## Rate limiting and retry

All GraphQL calls go through a single `request()` wrapper in
[`scripts/snapshot_pilot.py`](scripts/snapshot_pilot.py).

| Parameter | Value |
|---|---|
| Inter-request sleep (after a successful call) | **0.7 s** |
| HTTP timeout per request | 60 s |
| Maximum attempts per call | **10** |
| Backoff schedule | `min(2 ** attempt + 1, 60)` seconds (i.e. 2, 3, 5, 9, 17, 33, 60, 60, 60, 60) |
| Retried on | HTTP 429, `requests` transport errors, JSON decode errors, GraphQL `errors` field |

If all 10 attempts fail the script aborts with a `RuntimeError` — there is
no silent fallback to partial data.

## Metrics

All metrics are computed per proposal on the deduplicated vote set, using the
`vp` (voting power) field of each vote.

### Gini coefficient (`gini_coefficient`)

Standard formula on a sorted, non-negative array of voting power values:

```
G = ( 2 * Σᵢ i·xᵢ  −  (n + 1) * Σᵢ xᵢ ) / ( n * Σᵢ xᵢ )
```

where `xᵢ` is the i-th value in ascending order and `n` is the number of
voters. A value of 0 means perfect equality (all voters have the same
voting power); 1 means perfect concentration (one voter holds all the power).
Returns 0 if there are no votes or if total voting power is 0.

### Top-10 share (`top10_share`)

Sum of the 10 largest voting-power values divided by the total voting power
of the proposal. Range `[0, 1]`. Returns 0 if there are no votes.

### Per-DAO, per-quarter aggregation

Each proposal is assigned to a calendar quarter using its `created` UNIX
timestamp interpreted as UTC. Aggregation is grouped by `(dao, quarter)`:

| Column | Definition |
|---|---|
| `mean_gini` | Mean of `gini_coefficient` across all proposals in the quarter |
| `mean_top10_share` | Mean of `top10_share` across all proposals in the quarter |
| `mean_voter_count` | Mean of `num_voters` across all proposals in the quarter |
| `proposal_count` | Number of proposals in the quarter |

Result is written as a tidy dataframe (one row per `(dao, quarter)`) to
`data/dao_quarterly_metrics.csv`.

## Integrity checks

After the fetch (or after loading the cache), the script runs three checks
and writes the full report to **`outputs/integrity_report.txt`** in addition
to printing it:

- **(a)** Number of proposals fetched per DAO.
- **(b)** Any proposal whose fetched vote count is exactly 1000 — flagged as
  a possible truncation artefact for manual review.
- **(c)** Any proposal where the fetched vote count differs from the
  Snapshot-reported `votes` field on the proposal record. The first 50
  mismatches are listed; the total count is always reported.
- **(d)** Any proposal whose fetched vote count is exactly zero (these are
  excluded from per-proposal metrics by construction). Reported with proposal
  id and title so each can be manually inspected.

Across the seven DAOs, **2,328** closed proposals were fetched but only
**2,323** carry computable concentration metrics. The five-proposal gap is
exactly the zero-vote proposals from check (d): with no votes, the top-k voter
share and the Gini coefficient are mathematically undefined (a ratio over zero
total voting power), so they cannot enter the per-proposal metric set. They are
retained in the raw data and are not noise — they are substantively interesting
as zero-participation cases (proposals that closed without a single vote), and
are reported explicitly rather than silently dropped.

## Outputs

Raw data (one pair of files per DAO; used as the `--use-cache` cache and as
the on-disk record for resume):

- `data/raw/proposals_<DAO>.parquet` — every closed proposal returned by the
  API for one DAO, one row per proposal, before metric computation.
- `data/raw/votes_<DAO>.parquet` — every deduplicated vote for that DAO.

Parquet is written via pandas (pyarrow / fastparquet) when available; on
platforms without a pandas-compatible parquet engine the script falls back
to writing parquet via DuckDB (`COPY ... TO ... (FORMAT PARQUET)`), and only
falls back to CSV if neither is available. Files are written atomically
(`.tmp` + rename), so a crash during write cannot leave a half-written file.

> Note: the existing per-DAO files in `data/raw/` were written as CSV on the
> initial collection date (no parquet engine was available at that time);
> later DAOs (e.g. Aave on 2026-06-11) are written as parquet. Both formats
> are loaded transparently by `load_dao_raw()`.

### Resume / incremental fetch

The default fetch is resumable. On startup, the script checks each DAO in
`DAOS` for both a `proposals_<DAO>` and a `votes_<DAO>` file:

- If **both** files exist, the DAO is treated as complete: its data is loaded
  from disk and no network call is made for it.
- If **either** is missing, the DAO is re-fetched in full and re-saved when
  it completes.

This means a crash *between* DAOs costs nothing. To force a re-fetch,
delete the corresponding `proposals_<DAO>.*` and `votes_<DAO>.*` files.

**Within-DAO checkpoints.** While fetching a single DAO, after every
proposal's vote set completes, the proposal row and its votes are appended
to `data/raw/proposals_<DAO>.partial.csv` and
`data/raw/votes_<DAO>.partial.csv`. On restart, if a partial exists for a
DAO, those proposals are loaded back into memory and skipped during the
new fetch — only the proposals list (one paginated query) is re-fetched
from the API; no vote fetching is repeated. On successful DAO completion
the partial files are deleted; on the next process start, only the final
parquet/csv files are seen. A crash *within* a DAO therefore costs at most
the votes of the single proposal in progress when the crash occurred.

Derived datasets (computed from the raw data):

- `data/dao_governance_data.parquet` — one row per vote, schema preserved
  from the prior pipeline (`dao, space_id, proposal_id, proposal_title,
  voter, voting_power, choice, vote_timestamp`). Stored as parquet (zstd
  compressed) rather than CSV because the uncompressed CSV is >1 GB.
- `data/dao_summary.csv` — one row per proposal, schema preserved from the
  prior pipeline (`dao, space_id, proposal_id, proposal_title, num_voters,
  total_voting_power, gini_coefficient, top10_share`) plus a new `created`
  column (UNIX seconds, UTC).
- `data/dao_quarterly_metrics.csv` — per-DAO per-quarter aggregates.

Charts and reports:

- `outputs/dao_governance_pilot.png` — three-panel comparison chart from
  `snapshot_pilot.py`.
- `outputs/quarterly_gini_by_dao.png`,
  `outputs/quarterly_top10_by_dao.png`,
  `outputs/gini_vs_top10_scatter.png` — time-series and dissociation
  figures from `scripts/quarterly_figures.py`.
- `outputs/institutional_conditions_chart.png` — institutional-conditions
  bar chart from `institutional_analysis.py`.
- `outputs/integrity_report.txt` — the integrity-check report.
- `outputs/verification_report.txt` — the verification-pass report from
  `scripts/verify_run.py`.

## Reproducing

```bash
# Full fetch (long-running; resumable — skips any DAO whose raw files exist).
python scripts/snapshot_pilot.py

# Recompute metrics from the saved raw data without re-fetching.
python scripts/snapshot_pilot.py --use-cache

# Run the institutional-conditions analysis (reads data/dao_summary.csv).
python scripts/institutional_analysis.py

# Regenerate the per-quarter time-series and dissociation figures.
python scripts/quarterly_figures.py

# Run the four-check verification pass over the saved raw + derived data.
python scripts/verify_run.py
```
## Sampling frame note

Prior DAO studies commonly drew their samples from DeepDAO. DeepDAO has since
ceased updating and explicitly disclaims its use for research, so the expanded
study's sampling frame (see [`scripts/build_sampling_frame.py`](scripts/build_sampling_frame.py))
is built from primary sources instead: governance-token market capitalization
(CoinGecko) and Snapshot governance activity, with DeFiLlama treasury data as a
secondary indicator.