# Walkthrough

A component-by-component guide to the pipeline, written to be readable without
prior familiarity with the codebase. Technical terms are defined at first use.
METHODS.md gives the formal methods description; log.md records the chronology
of decisions.

---

## 1. Overview

For seven major DAOs (Uniswap, ENS, Aave, Lido, Gitcoin, Arbitrum, Optimism),
the pipeline downloads every vote cast on their Snapshot voting pages, computes
per-proposal voting-power concentration using two standard inequality measures,
and aggregates the results over time and across DAOs. The outputs are a set of
derived CSV files, a self-consistency report, and five charts. The pipeline
includes an independent verification pass over its own results.

## 2. Research question

The pipeline supports the following question: whether particular kinds of
institutional design in a DAO (whether it checks voter identity, whether
governance is separated from finance, whether it uses delegation, and so on)
correlate with less concentrated voting power in practice.
`institutional_analysis.py` provides an initial approach by pairing the metrics
with hand-coded institutional attributes. This dataset also serves as the
foundation for an expanded study, which `build_sampling_frame.py` prepares.

## 3. Vocabulary

Technical terms used in this document, defined on first use.

| Term | Definition |
|---|---|
| **DAO** | Decentralized Autonomous Organization. An online organization governed by holders of its governance token, who decide matters by voting on proposals. Uniswap, Aave, and ENS are standard examples. |
| **Proposal** | A single vote, comparable to a motion at a meeting. It has a title, a start and end time, a set of choices, and a list of voters who cast a vote on it. |
| **Snapshot** (the service) | Snapshot.org is the off-chain voting platform used by most DAOs. "Off-chain" means the votes are not written directly to the Ethereum blockchain (which would cost gas per voter); Snapshot signs and stores them off-chain and treats them as authoritative. Each DAO has a *space* on Snapshot with an id such as `"uniswapgovernance.eth"`. |
| **Snapshot space** | A DAO's page on Snapshot, identified by a string ending in `.eth`. |
| **Voting power (`vp`)** | The number of votes a single voter address holds, usually equal to the number of governance tokens held at the moment the proposal was created. Delegates hold their delegators' voting power in addition to their own. |
| **GraphQL** | A query language for APIs. Rather than requesting different URLs (REST) or writing SQL against a database, the client sends a query specifying exactly which fields it wants, and the server returns only those. It uses HTTP POST. Snapshot's API is GraphQL. |
| **Gini coefficient** | A value between 0 and 1 measuring how unequally a quantity is distributed. 0 indicates perfect equality; 1 indicates that a single holder has everything. It originates in economics (income inequality). |
| **Top-10 share** | The fraction of total voting power held by the ten largest voters on a proposal, between 0 and 1. It differs from the Gini coefficient: the top-10 share considers only the largest voters, whereas the Gini coefficient describes the whole distribution. |
| **Pagination** | The pattern in which an API returns results in chunks of at most N rows, requiring repeated calls to retrieve the remainder. |
| **Cursor pagination** | Pagination by requesting the next batch starting after a specific marker (a timestamp, an id, and so on). It contrasts with offset pagination ("skip the first 5000, then return 1000"), which some APIs cap. |
| **CSV** | Comma-separated values. A plain-text tabular format, human-readable but verbose. |
| **Parquet** | A binary tabular format with the same rows and columns as CSV but compressed and columnar, often about ten times smaller. It is not human-readable and requires pandas, DuckDB, or a similar tool to open. |
| **429** | The HTTP status code indicating that requests are arriving too quickly. It is the standard rate-limiting signal. |
| **Exponential backoff** | A retry strategy in which the wait after a failed request increases with each successive retry (2s, then 4s, then 8s, and so on), reducing load on a struggling server. |

## 4. Data source

The sole data source is Snapshot's public GraphQL API.

- Endpoint: `https://hub.snapshot.org/graphql`
- Authentication: none required.
- Rate limit: no strict published figure; the pipeline self-throttles to one
  request every 0.7 seconds and backs off on any HTTP 429.

### Not Etherscan, not Dune, no SQL

The reasons for not using Etherscan, Dune, or SQL:

- **Etherscan** is a block explorer that shows on-chain transactions. Snapshot
  votes are off-chain (cryptographic signatures stored by Snapshot's
  infrastructure to avoid gas costs), so Etherscan cannot see them. Etherscan
  would apply to MakerDAO's on-chain votes but not to the DAOs in this
  pipeline, all of which use Snapshot.
- **Dune** is a SQL analytics platform built on an indexed blockchain database.
  Dune indexes some Snapshot data through community-built tables, but
  Snapshot's own API is the source of truth for its votes, and querying it
  directly avoids depending on a community query being kept current.
- **SQL** is absent because Snapshot is a GraphQL API rather than a SQL
  database. The queries below are GraphQL.

## 5. Queries in the repo

The repository contains a small number of queries, each a Python string literal
inside a script. Below, `$name` denotes a variable filled in at call time, which
is GraphQL's syntax for parameters.

### 5.1 One page of a DAO's closed proposals

Location: [scripts/snapshot_pilot.py](scripts/snapshot_pilot.py), constant
`PROPOSALS_QUERY`.

```graphql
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
```

Field by field:

- `query ($space: String!, $cursor: Int!)`: the query takes two parameters, the
  DAO's space id (a string such as `"aavedao.eth"`) and a cursor (an integer
  UNIX timestamp).
- `proposals(...)`: requests proposals from the server.
- `first: 1000`: returns at most 1000 (the Snapshot maximum).
- `where: { space: $space }`: restricts to proposals from this DAO.
- `state: "closed"`: restricts to proposals whose voting has finished.
- `created_gte: $cursor`: restricts to proposals created at or after this
  timestamp. This is the cursor-pagination mechanism: the next page is retrieved
  by calling again with the cursor set to the last proposal's `created` field.
- `orderBy: "created", orderDirection: asc`: oldest first, so the cursor
  advances forward.
- Returned fields: id (unique identifier), title, votes (Snapshot's own count of
  voters), created (start timestamp), end (end timestamp), and the space id and
  name for context.

### 5.2 One page of votes for one proposal

Location: [scripts/snapshot_pilot.py](scripts/snapshot_pilot.py), constant
`VOTES_QUERY`.

```graphql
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
```

- Takes the proposal id and a cursor.
- Returns up to 1000 individual votes on this proposal, oldest first, at or after
  the cursor timestamp.
- Fields: vote id, voter (Ethereum wallet address), vp (voting power at the
  moment the vote was cast), choice (the option selected), created (timestamp).

### 5.3 Proposal-level totals (used only by the verifier)

Location: [scripts/verify_run.py](scripts/verify_run.py), constant
`PROPOSAL_QUERY`.

```graphql
query ($id: String!) {
  proposal(id: $id) {
    id
    scores_total
    votes
  }
}
```

- Takes one proposal id.
- Returns `scores_total`, the total voting power across all voters as summed by
  Snapshot itself. The verifier compares the local `sum(vp)` against this value.
- `votes`: Snapshot's own count of the number of voters (the number of voter
  addresses, not the sum of vp).

### 5.4 Whether a set of Snapshot spaces exist

Location: [scripts/investigate_aave.py](scripts/investigate_aave.py) and
[scripts/build_sampling_frame.py](scripts/build_sampling_frame.py).

```graphql
query ($ids: [String]!) {
  spaces(first: 100, where: { id_in: $ids }) {
    id
    name
    proposalsCount
    activeProposals
    followersCount
  }
}
```

- Takes a list of candidate space ids such as `["aave.eth", "aavedao.eth",
  ...]`.
- Returns those that exist. Spaces that do not exist are omitted from the
  result. This is how the pipeline determined that `aave.eth` does not exist on
  Snapshot but `aavedao.eth` does.

### 5.5 Free-text search for spaces matching a pattern

Location: [scripts/build_sampling_frame.py](scripts/build_sampling_frame.py),
constant `SPACES_PAGE`.

```graphql
query ($first: Int!, $skip: Int!) {
  spaces(first: $first, skip: $skip, orderBy: "followersCount",
         orderDirection: desc) {
    id
    name
    proposalsCount
    followersCount
  }
}
```

- Snapshot's API has no substring-match filter on the id or name of a space, so
  this query retrieves the top N spaces sorted by follower count and filters them
  client-side. It is used for the VitaDAO discovery pass, which locates any space
  whose id or name contains "vita" or "molecule".

## 6. The pipeline, top to bottom

The order of execution and the data that flows between stages:

```
  (once, when adding a new DAO)
  ┌─────────────────────────────┐
  │ investigate_aave.py         │      confirms which Snapshot space id
  │  or build_sampling_frame.py │      is really the DAO's, before
  └─────────────────────────────┘      committing to fetching it
                │
                ▼    (add to DAOS dict in snapshot_pilot.py)
  ┌─────────────────────────────┐
  │ snapshot_pilot.py           │
  │                             │
  │  for each DAO:              │
  │    1. fetch all closed      │      writes data/raw/proposals_<DAO>.*
  │       proposals             │
  │    2. fetch all votes for   │      appends to data/raw/*.partial.csv
  │       each proposal         │      (crash safety within a DAO)
  │    3. save per-DAO parquet  │      writes data/raw/votes_<DAO>.*
  │                             │      deletes partials
  │  after all DAOs:            │
  │    4. compute Gini + top-10 │      writes data/dao_summary.csv
  │       per proposal          │
  │    5. bucket by quarter,    │      writes data/dao_quarterly_metrics.csv
  │       average per DAO+q     │
  │    6. run integrity checks  │      writes outputs/integrity_report.txt
  │    7. draw 3-panel chart    │      writes outputs/dao_governance_pilot.png
  │    8. write consolidated    │      writes data/dao_governance_data.parquet
  │       parquet of every vote │
  └─────────────────────────────┘
                │
                ▼
  ┌─────────────────────────────┐
  │ verify_run.py               │      four independent checks against the
  │                             │      saved outputs; writes
  │                             │      outputs/verification_report.txt
  └─────────────────────────────┘
                │
                ▼
  ┌─────────────────────────────┐
  │ quarterly_figures.py        │      three PNGs:
  │                             │      quarterly_gini_by_dao.png
  │                             │      quarterly_top10_by_dao.png
  │                             │      gini_vs_top10_scatter.png
  └─────────────────────────────┘
                │
                ▼
  ┌─────────────────────────────┐
  │ institutional_analysis.py   │      merges dao_summary.csv with
  │                             │      hand-coded institutional_conditions.csv;
  │                             │      writes outputs/institutional_conditions_chart.png
  └─────────────────────────────┘

  (separately, one-off, for the expanded study)
  ┌─────────────────────────────┐
  │ build_sampling_frame.py     │      resolves ~56 candidate DAOs' spaces,
  │                             │      market caps, treasuries; writes
  │                             │      data/sampling_frame_2026-06.csv
  └─────────────────────────────┘
```

## 7. Each script in detail

### 7.1 `snapshot_pilot.py` (the main pipeline)

The single script that performs the fetching and produces the primary outputs.

**Command line:**

- `python scripts/snapshot_pilot.py`: full run, resumable (if a DAO's raw file
  already exists, its fetch is skipped).
- `python scripts/snapshot_pilot.py --use-cache`: skips fetching entirely and
  recomputes the derived files from whatever is already on disk.

**Inputs:**

- The `DAOS` dictionary at the top of the file (7 DAOs, each with a
  human-readable name and a Snapshot space id).
- Any files already present in `data/raw/`, which are loaded from disk rather
  than re-fetched.

**Outputs (all under [dao-governance-analysis/](.)):**

| Path | Description |
|---|---|
| `data/raw/proposals_<DAO>.parquet` (or `.csv`) | One row per proposal for that DAO. |
| `data/raw/votes_<DAO>.parquet` (or `.csv`) | One row per vote for that DAO. Several million rows for Aave, Arbitrum, and Optimism. |
| `data/raw/proposals_<DAO>.partial.csv` | Temporary within-run checkpoint, deleted when the DAO's fetch completes. |
| `data/raw/votes_<DAO>.partial.csv` | The same. |
| `data/dao_governance_data.parquet` | All DAOs combined, one row per vote across all 7 DAOs. About 173 MB. |
| `data/dao_summary.csv` | One row per proposal, with metrics. Over 2,300 rows. Small enough to commit. |
| `data/dao_quarterly_metrics.csv` | Aggregated to (DAO, calendar quarter). About 126 rows. |
| `outputs/integrity_report.txt` | Self-consistency check results (see section 8). |
| `outputs/dao_governance_pilot.png` | The main three-panel comparison chart. |

**Key functions (approximately in order of use):**

- `request(query, variables)`: the single wrapper for every GraphQL call. It
  sleeps 0.7 seconds between successful calls and retries up to 10 times with
  exponential backoff on any failure. It is the only place that contacts
  Snapshot.
- `fetch_all_proposals(dao_name, space_id)`: loops the query in 5.1 until
  Snapshot returns fewer than 1000 rows. It deduplicates on proposal id
  (required because `created_gte` is inclusive, so the last row of one page
  reappears on the next).
- `fetch_all_votes(dao_name, proposal_id)`: the same approach for query 5.2,
  deduplicating on both vote id and voter address.
- `_fetch_dao(dao_name, space_id)`: orchestrates the fetch of one DAO and writes
  the per-proposal checkpoint during the process.
- `fetch_all(daos)`: the top-level loop, which skips any DAO already on disk.
- `save_dao_raw` / `load_dao_raw`: persistence helpers. They attempt to write
  parquet and fall back to CSV if no parquet engine is installed.
- `_write_parquet` / `_read_parquet`: parquet helpers that fall back to DuckDB
  if pandas' engine is missing (encountered on Windows ARM64).
- `gini_coefficient(values)`: implements the standard formula (sorted array,
  indexed sum divided by mean).
- `top_k_share(values, k=10)`: sorts descending, sums the top ten, and divides
  by the total.
- `compute_metrics(proposals_df, votes_df)`: converts the raw data into the
  three main dataframes.
- `integrity_checks(proposals_df, votes_df)`: writes the report file.
- `write_outputs(...)`: writes all derived CSVs and the consolidated parquet.
- `build_chart(summary_df)`: draws the three-panel PNG.
- `main()`: argument parsing and orchestration.

### 7.2 `verify_run.py` (independent verification)

Runs after `snapshot_pilot.py` and independently rechecks four things. It uses
different code paths, so a bug in the pipeline cannot conceal itself.

**Checks:**

1. **Metric recomputation**: implements the Gini coefficient a second way
   (Lorenz-curve area rather than the index-sum formula the pipeline uses) and
   the top-10 share a second way (`np.partition` rather than a sort). It runs
   both on 50 random proposals and confirms agreement to about 1e-16 (float
   epsilon).
2. **External totals**: takes 30 random proposals, calls the API in 5.3 to
   obtain Snapshot's own `scores_total`, and compares it to the local sum(vp).
   Agreement is expected within 0.1%.
3. **Structural assertions**: (a) no duplicate voter within any proposal; (b) all
   Gini values in [0, 1]; (c) all top-10 shares in (0, 1]; (d) top-10 share equal
   to 1.0 wherever there are at most 10 voters (which must hold mechanically);
   (e) no proposal in the metrics with zero voters.
4. **Aggregation**: selects one random (DAO, quarter) row from the quarterly file
   and recomputes it independently from the per-proposal file. It must match
   exactly.

**Output:** [outputs/verification_report.txt](outputs/verification_report.txt).

If any check fails, the report records the failure, indicating a problem to
resolve before any results are written up.

### 7.3 `quarterly_figures.py` (three time-series charts)

Reads `data/dao_quarterly_metrics.csv` and `data/dao_summary.csv`. Writes three
PNGs:

1. `quarterly_gini_by_dao.png`: one line per DAO showing mean Gini in each
   calendar quarter.
2. `quarterly_top10_by_dao.png`: the same for the top-10 share.
3. `gini_vs_top10_scatter.png`: one point per DAO at (mean Gini, mean top-10
   share), showing that the two metrics can diverge (Arbitrum has high Gini but
   only moderate top-10; Lido has moderate Gini but very high top-10).

### 7.4 `institutional_analysis.py` (institutional conditions)

Reads `data/dao_summary.csv` and `data/institutional_conditions.csv` (the
hand-coded table of which DAOs check identity, separate finance from governance,
and so on). It merges them by DAO, averages the metrics per DAO, and draws a bar
chart in which each DAO is coloured by whether it has each institutional feature.
It is the most direct approach to the research question and is kept deliberately
simple, with no involvement in fetching.

### 7.5 `investigate_aave.py` (Aave space resolution)

Written after the discovery that `aave.eth` returned zero closed proposals. It
queries the API with a batch of candidate space ids (`aavedao.eth`,
`aavegov.eth`, and others) and reports which exist and how many closed proposals
each has. It selects the largest as the likely canonical space (`aavedao.eth`,
with 948 closed proposals, which the pipeline now uses in `DAOS`). It is retained
as a reproducible record of that decision.

### 7.6 `build_sampling_frame.py` (expanded study)

Not part of the pilot pipeline; a separate one-off. It takes ~56 candidate DAOs
(48 from Pahari et al. (2026) plus 8 additional ones) and, for each:

1. Resolves the Snapshot space via the 5.4 batch query.
2. Counts its closed proposals via the 5.1 query.
3. Looks up the token's market cap on CoinGecko.
4. Looks up the DAO's treasury on DeFiLlama.
5. Applies a mechanical filter (at least 30 closed proposals) and a significance
   filter (either presence in Pahari's list or a market cap above a floor set
   after inspecting the distribution).

Writes `data/sampling_frame_2026-06.csv`.

## 8. Output files

### `data/dao_summary.csv` (one row per proposal)
Columns: `dao, space_id, proposal_id, proposal_title, num_voters,
total_voting_power, gini_coefficient, top10_share, created` (created is a UNIX
timestamp). The paper's tables are built from this file.

### `data/dao_quarterly_metrics.csv` (one row per (DAO, quarter))
Columns: `dao, quarter, mean_gini, mean_top10_share, mean_voter_count,
proposal_count`. Quarter is a string such as `"2024Q1"`. Used by the time-series
figures.

### `data/dao_governance_data.parquet` (one row per vote)
The full database of roughly 10.7M rows. Stored as parquet because the CSV
equivalent would be about 1.6 GB. Not committed to git (listed in `.gitignore`).

### `data/raw/proposals_<DAO>.parquet` / `.csv` (per-DAO cache)
The same columns as the summary CSV plus `end` (UNIX timestamp) and
`reported_votes` (Snapshot's own vote count for the proposal). Loaded on
`--use-cache` runs.

### `data/raw/votes_<DAO>.parquet` / `.csv` (per-DAO vote cache)
Columns: `dao, space_id, proposal_id, voter, voting_power, choice,
vote_timestamp`. The raw fact table.

### `data/institutional_conditions.csv` (7-row hand-coded table)
One row per DAO in the pilot, with columns coding institutional features
(identity mechanism, governance/finance separation, delegation, and others).
Aave has no row because it was added after the coding was completed.

### `data/sampling_frame_2026-06.csv` (56-row sampling frame)
The information needed to decide which DAOs enter the expanded study: Snapshot
presence, proposal counts, market cap, treasury, and verdicts.

### `data/pahari_table1_candidates.txt` (48-name list)
The verbatim source: Pahari et al. (2026, arXiv:2604.25959) Table I. A text file,
one comma-separated block. Not machine-consumed; a source record only.

### `outputs/integrity_report.txt` (self-consistency report)
Written by `snapshot_pilot.py` at the end of every run.

- (a) Number of proposals fetched per DAO.
- (b) Any proposal whose fetched vote count is exactly 1000 (a possible sign of
  silent truncation).
- (c) Any proposal where the fetched vote count differs from Snapshot's own
  reported `votes` count. (One Arbitrum proposal shows +4: Snapshot undercounts,
  and the fetch here is more complete.)
- (d) Any proposal with zero fetched votes (excluded from metrics).

### `outputs/verification_report.txt` (verification report)
Written by `verify_run.py`. Four PASS/FAIL sections corresponding to the four
checks in section 7.2.

### `outputs/dao_governance_pilot.png` (main comparison chart)
Three horizontal bar panels, one bar per DAO: mean Gini, mean top-10 percentage,
and mean voters per proposal.

### `outputs/quarterly_gini_by_dao.png` (Gini over time)
One line per DAO across all observed calendar quarters.

### `outputs/quarterly_top10_by_dao.png` (top-10 over time)
The same for the top-10 share.

### `outputs/gini_vs_top10_scatter.png` (dissociation chart)
One point per DAO. It shows that the Gini coefficient and the top-10 share do not
tell the same story: Arbitrum has an extreme Gini but only a 76% top-10 share
(power concentrated across many large holders rather than only ten), while Lido
shows the opposite.

### `outputs/institutional_conditions_chart.png` (institutional grouping)
Bars coloured by institutional-design category, indicating whether DAOs with
identity checks or governance/finance separation tend to have less concentration.

### `outputs/fetch_log.txt` (last run's log)
The full text log with per-proposal progress. Regenerated on every run;
gitignored.

## 9. Design decisions

Rationale for the main design choices.

### Cursor pagination rather than offset
Snapshot caps offset pagination (`skip`) at 5000. Any DAO with more than 5000
closed proposals, or any proposal with more than 5000 votes, would be silently
truncated, with no error and simply missing rows. Cursor pagination on
`created_gte` has no such cap.

### `created_gte` (inclusive) rather than `created_gt` (exclusive)
With strict `created_gt`, any two records sharing the same `created` timestamp at
a page boundary could be skipped. With `_gte` plus id-based deduplication, the
boundary record appears on both pages, one copy is discarded, and nothing is
lost.

### Per-DAO files rather than one large file
So that a crash mid-fetch, whether from the network or otherwise, does not cost
the DAOs already completed. The resume logic checks each DAO's file individually
and skips those already saved.

### Within-DAO partial checkpoints
Aave alone has 948 proposals with up to about 50,000 votes each, so losing a
partial DAO's progress is costly. The `.partial.csv` files are appended after
every proposal.

### Parquet for the large files
The CSV form of 10.7M votes is about 1.6 GB; the parquet form of the same data is
173 MB. The trade-off is that parquet is not human-readable, though it opens in
pandas or DuckDB.

### A separate `verify_run.py`
If the code that produced the numbers also verified them, the verification would
only confirm that the code agrees with itself. `verify_run.py` implements every
metric a second way and cross-checks against Snapshot's own totals, so a pipeline
bug would have to be mirrored in three other places to escape detection.

### No SQL, Etherscan, or Dune
Snapshot votes live off-chain in Snapshot's own database rather than on Ethereum,
and Snapshot exposes them through GraphQL. There is no SQL database to query and
no on-chain transaction to look up.

### The public API rather than a paid tier
The public API is sufficient at 0.7 s per call. A full fetch takes about 4.5
hours end to end, which is acceptable as a one-off, particularly with resume.

## 10. Summary

The pipeline in brief:

1. A resumable pipeline that fetches every closed Snapshot proposal and every
   individual vote for 7 major DAOs (2,328 proposals, 10.7M votes, about 173 MB
   parquet after deduplication).
2. Two governance-concentration metrics computed per proposal (Gini coefficient,
   top-10 share), aggregated to (DAO, calendar quarter).
3. Cursor pagination (`created_gte` plus id deduplication), because Snapshot caps
   `skip` at 5000, which would silently drop rows on large DAOs.
4. Rate limiting (0.7 s) and up to 10 exponential-backoff retries on HTTP 429 and
   transient errors.
5. A separate verification pass with independent metric implementations and
   cross-checks against Snapshot's own `scores_total`. All four checks currently
   pass.
6. Findings to date: the Gini coefficient and top-10 share dissociate (Arbitrum's
   Gini is 0.996 but its top-10 share is 76.5%; Lido's Gini is 0.838 but its
   top-10 share is 93.8%). Both are reported; the primary outcome measure is a
   pending decision.

## 11. Shorthand and recurring terms

| Shorthand | Meaning |
|---|---|
| "The 1,000-vote cap" | Snapshot returns at most 1000 rows per page for votes. Without pagination, that is the ceiling. |
| "The 5000 skip cap" | Snapshot will not accept a `skip` parameter above 5000. |
| "created_gte cursor" | The pagination scheme described in section 9. |
| "vp" | Voting power (see the vocabulary in section 3). |
| "scores_total" | Snapshot's own reported sum of vp across all votes on a proposal. |
| "Pahari's 48" | Pahari et al. (2026), arXiv:2604.25959, Table I, a published DAO sample the expanded study aligns with. |
| "The dissociation" | The Gini coefficient and top-10 share pointing in different directions for the same DAO. |
| "The 4-check verifier" | `verify_run.py`. |
| "Institutional conditions" | The hand-coded features of each DAO's design (identity, governance/finance separation, and others), in `institutional_conditions.csv`. |
