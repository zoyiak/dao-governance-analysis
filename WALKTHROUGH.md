# Walkthrough — plain-English guide

This file explains everything in this repo without assuming you write code
for a living. If a term isn't obvious, it's defined the first time it
appears. Cross-reference with [METHODS.md](METHODS.md) for the paper-style
version and [log.md](log.md) for the timeline of decisions.

---

## 1. What this project does, in one paragraph

For a small set of major DAOs (Uniswap, ENS, Aave, Lido, Gitcoin,
Arbitrum, Optimism), we download every vote that has ever been cast on
their Snapshot voting pages, compute how *concentrated* voting power is
per proposal — using two standard inequality measures — and aggregate
those over time and across DAOs. The finished product is a set of clean
CSV files, a report of self-consistency checks, and five charts. It's a
data pipeline plus its own auditor.

## 2. The research question it serves

Do certain kinds of institutional design in a DAO (does it check voter
identity, is governance separated from money, does it have delegation,
etc.) correlate with less concentrated voting power in practice?
`institutional_analysis.py` takes the first crack at that by pairing the
metrics with hand-coded institutional attributes. This pilot dataset is
also the foundation for an expanded study — that's what
`build_sampling_frame.py` is preparing.

## 3. Vocabulary — every technical word you'll see

| Term | Plain English |
|---|---|
| **DAO** | Decentralized Autonomous Organization. An online organization run by whoever holds its governance token, deciding things by voting on proposals. Uniswap, Aave, ENS etc. are the standard examples. |
| **Proposal** | A single vote — like a motion at a meeting. Has a title, a start/end time, a set of choices, and a list of voters who cast a vote on it. |
| **Snapshot** (the service) | Snapshot.org is the off-chain voting platform most DAOs use for polls. "Off-chain" means the votes are not written on the Ethereum blockchain directly (which would cost gas per voter); instead Snapshot signs and stores them off-chain and treats them as authoritative. Every DAO has a *space* on Snapshot with an id like `"uniswapgovernance.eth"`. |
| **Snapshot space** | The DAO's page on Snapshot. Identified by a string ending in `.eth`. |
| **Voting power (`vp`)** | How many "votes" a single voter address has. Usually equal to how many governance tokens they hold at the moment the proposal was created. Delegates get their delegators' voting power added. |
| **GraphQL** | A way to ask an API for data. Instead of hitting different URLs (REST) or writing SQL to a database, you send a text query saying exactly which fields you want, and the server returns just those. Uses HTTP POST. Snapshot's API is GraphQL. |
| **Gini coefficient** | A number between 0 and 1 measuring how unequally something is distributed. 0 means everyone has an equal amount; 1 means one person has everything. Comes from economics (income inequality). |
| **Top-10 share** | The fraction of total voting power held by the ten largest voters on a proposal. Between 0 and 1. Different from Gini: top-10 only looks at the very top; Gini describes the whole distribution. |
| **Pagination** | When an API returns results in chunks of at most N rows, and you have to call it repeatedly to get the rest. |
| **Cursor pagination** | You paginate by saying "give me the next batch starting *after this specific marker*" (a timestamp, an id, etc.). Contrast with offset pagination ("skip the first 5000, then give me 1000") which some APIs cap. |
| **CSV** | Comma-separated values. A plain-text spreadsheet. Human-readable, verbose. |
| **Parquet** | A binary tabular format. Same rows and columns as CSV but compressed and columnar — often 10× smaller than CSV. Not human-readable; needs pandas / DuckDB / etc. to open. |
| **429** | HTTP status code meaning "you're calling me too fast". Standard signal for rate limiting. |
| **Exponential backoff** | When a request fails, wait; if it fails again, wait *longer* each retry (2s, then 4s, then 8s...). Reduces load on a struggling server. |

## 4. Where the data comes from

**Sole data source: Snapshot's public GraphQL API.**

- Endpoint: `https://hub.snapshot.org/graphql`
- Authentication: none required.
- Rate limit: no strict published number; we self-throttle to one request
  every 0.7 seconds and back off on any HTTP 429.

### **Not** Etherscan. **Not** Dune. **No SQL anywhere.**

If someone asks why not Etherscan or Dune, here are the honest reasons:

- **Etherscan** is a *block explorer* — it shows on-chain transactions.
  Snapshot votes are *off-chain* (they're cryptographic signatures stored
  by Snapshot's infrastructure to avoid gas costs), so Etherscan cannot
  see them. Etherscan would work for MakerDAO's on-chain votes, but not
  for the DAOs in this pilot, which all use Snapshot.
- **Dune** is a SQL analytics platform on top of an indexed blockchain
  database. Dune does index some Snapshot data via community-built
  tables, but Snapshot's own API is *the source of truth* for its own
  votes, and querying it directly avoids depending on a community query
  being kept up to date.
- **SQL** isn't in this repo because Snapshot is a GraphQL API, not a
  SQL database. The queries below are GraphQL, not SQL.

## 5. Every query in the repo, translated

There are only a handful of queries. Each is a Python string literal
inside a script. Below, `$name` means "a variable that gets filled in at
call time" — GraphQL's syntax for parameters.

### 5.1 Get one page of a DAO's closed proposals

**Where:** [scripts/snapshot_pilot.py](scripts/snapshot_pilot.py),
constant `PROPOSALS_QUERY`.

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

Line by line:

- `query ($space: String!, $cursor: Int!)` — this query takes two
  parameters: the DAO's space id (a string like `"aavedao.eth"`) and a
  cursor (an integer UNIX timestamp).
- `proposals(...)` — ask the server for proposals.
- `first: 1000` — return at most 1000 (the maximum Snapshot allows).
- `where: { space: $space }` — only proposals from this DAO.
- `state: "closed"` — only proposals whose voting is finished.
- `created_gte: $cursor` — only proposals created *at or after* this
  timestamp. This is the cursor-pagination trick: to get "the next page",
  we call again with cursor = the last proposal's `created` field.
- `orderBy: "created", orderDirection: asc` — oldest first, so we can
  walk forward with the cursor.
- The fields returned: id (unique identifier), title, votes
  (Snapshot's own count of how many people voted), created (start
  timestamp), end (end timestamp), and the space id + name for context.

### 5.2 Get one page of votes for one proposal

**Where:** [scripts/snapshot_pilot.py](scripts/snapshot_pilot.py),
constant `VOTES_QUERY`.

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
- Returns up to 1000 individual votes cast on this proposal, oldest
  first, at or after the cursor timestamp.
- Fields: vote id, voter (Ethereum wallet address), vp (voting power at
  the moment the vote was cast), choice (which option the voter picked),
  created (timestamp).

### 5.3 Get proposal-level totals (used only by the verifier)

**Where:** [scripts/verify_run.py](scripts/verify_run.py), constant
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
- Returns `scores_total` — the total voting power across all voters
  summed by Snapshot itself. We compare our own local `sum(vp)` to this
  as a cross-check.
- `votes` — Snapshot's own count of the number of voters (not the sum
  of vp; the number of voter addresses).

### 5.4 Look up whether a set of Snapshot spaces exist

**Where:** [scripts/investigate_aave.py](scripts/investigate_aave.py) and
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

- Takes a *list* of candidate space ids like `["aave.eth",
  "aavedao.eth", ...]`.
- Returns the ones that actually exist. Spaces that don't exist are
  silently omitted from the result. This is how we discovered that
  `aave.eth` doesn't exist on Snapshot but `aavedao.eth` does.

### 5.5 Free-text search for spaces matching a pattern

**Where:** [scripts/build_sampling_frame.py](scripts/build_sampling_frame.py),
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

- Snapshot's API has *no* substring-match filter on the id or name of a
  space, so we cheat: pull the top N spaces sorted by follower count and
  grep client-side. Used for the VitaDAO discovery pass (find any space
  whose id or name contains "vita" or "molecule").

## 6. The pipeline, top to bottom

Order things run in, and what flows between them:

```
  (once, when adding a new DAO)
  ┌─────────────────────────────┐
  │ investigate_aave.py         │      confirms which Snapshot space id
  │  or build_sampling_frame.py │      is really the DAO's, before we
  └─────────────────────────────┘      commit to fetching it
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

## 7. Each script, in detail

### 7.1 `snapshot_pilot.py` — the main pipeline

The one script that does the fetching and produces the primary outputs.

**Command line:**

- `python scripts/snapshot_pilot.py` — full run; resumable (if a DAO's
  raw file already exists, skip fetching it).
- `python scripts/snapshot_pilot.py --use-cache` — skip fetching
  entirely; just recompute the derived files from whatever is already on
  disk.

**Inputs:**

- The `DAOS` dictionary at the top of the file (7 DAOs, each with a
  human name and a Snapshot space id).
- Any files already sitting in `data/raw/` (they're loaded from disk
  instead of re-fetched).

**Outputs (all under [dao-governance-analysis/](.)):**

| Path | What it is |
|---|---|
| `data/raw/proposals_<DAO>.parquet` (or `.csv`) | One row per proposal for that DAO. |
| `data/raw/votes_<DAO>.parquet` (or `.csv`) | One row per vote for that DAO. Millions of rows for Aave, Arbitrum, Optimism. |
| `data/raw/proposals_<DAO>.partial.csv` | Temporary within-run checkpoint. Deleted when the DAO's fetch completes. |
| `data/raw/votes_<DAO>.partial.csv` | Same. |
| `data/dao_governance_data.parquet` | Everything mashed together — one row per vote across all 7 DAOs. About 173 MB. |
| `data/dao_summary.csv` | One row per proposal, with metrics. 2,300+ rows. Small enough to commit. |
| `data/dao_quarterly_metrics.csv` | Aggregated to (DAO, calendar quarter). ~126 rows. |
| `outputs/integrity_report.txt` | Self-consistency check results (see 8.3 below). |
| `outputs/dao_governance_pilot.png` | The main 3-panel comparison chart. |

**Key functions inside** (roughly in order the file uses them):

- `request(query, variables)` — one wrapper for every GraphQL call.
  Sleeps 0.7 seconds between successful calls, retries up to 10 times
  with exponential backoff on any failure. This is the *only* place that
  talks to Snapshot.
- `fetch_all_proposals(dao_name, space_id)` — loops the query in 5.1
  until Snapshot returns fewer than 1000 rows. Deduplicates on proposal
  id (needed because `created_gte` is inclusive, so the last row of one
  page reappears on the next).
- `fetch_all_votes(dao_name, proposal_id)` — same idea for query 5.2.
  Deduplicates on both vote id and voter address.
- `_fetch_dao(dao_name, space_id)` — orchestrates fetching one DAO and
  writes the per-proposal checkpoint as it goes.
- `fetch_all(daos)` — top-level loop; skips any DAO already on disk.
- `save_dao_raw / load_dao_raw` — persistence helpers. Try to write
  parquet; fall back to CSV if no parquet engine is installed.
- `_write_parquet / _read_parquet` — parquet helpers that fall back to
  DuckDB if pandas' engine is missing (we hit this on Windows ARM64).
- `gini_coefficient(values)` — implements the standard formula (sorted
  array, indexed sum divided by mean).
- `top_k_share(values, k=10)` — sorts descending, sums the top ten,
  divides by the total.
- `compute_metrics(proposals_df, votes_df)` — turns the raw data into
  the three main dataframes.
- `integrity_checks(proposals_df, votes_df)` — writes the report file.
- `write_outputs(...)` — writes all derived CSVs and the consolidated
  parquet.
- `build_chart(summary_df)` — draws the 3-panel PNG.
- `main()` — argument parsing and the orchestrator.

### 7.2 `verify_run.py` — the independent auditor

Runs **after** `snapshot_pilot.py` and independently re-checks four
things. Uses different code paths so a bug in the pipeline can't hide
from itself.

**Checks:**

1. **Metric recomputation** — implements Gini a *second* way (Lorenz
   curve area, not the index-sum formula the pipeline uses) and top-10 a
   *second* way (`np.partition`, not sort). Runs both on 50 random
   proposals and confirms they agree to ~1e-16 (float epsilon).
2. **External totals** — takes 30 random proposals, calls the API in
   5.3 to get Snapshot's own `scores_total`, and compares to our local
   sum(vp). Should be within 0.1%.
3. **Structural assertions** — (a) no duplicate voter within any
   proposal; (b) all Gini values in [0, 1]; (c) all top-10 shares in
   (0, 1]; (d) top-10 share = 1.0 wherever there are ≤10 voters (this
   must hold mechanically); (e) no proposal in the metrics with zero
   voters.
4. **Aggregation** — picks one random (DAO, quarter) row from the
   quarterly file and recomputes it independently from the per-proposal
   file. Must match exactly.

**Output:** [outputs/verification_report.txt](outputs/verification_report.txt).

If any check fails, the report says so, and you have a real problem
before writing anything about the results.

### 7.3 `quarterly_figures.py` — the three time-series charts

Reads `data/dao_quarterly_metrics.csv` and `data/dao_summary.csv`.
Writes three PNGs:

1. `quarterly_gini_by_dao.png` — one line per DAO showing mean Gini in
   each calendar quarter.
2. `quarterly_top10_by_dao.png` — same for the top-10 share.
3. `gini_vs_top10_scatter.png` — one dot per DAO at (mean Gini, mean
   top-10 share). Shows visually that the two metrics can disagree
   (Arbitrum has high Gini but only moderate top-10; Lido has moderate
   Gini but very high top-10).

### 7.4 `institutional_analysis.py` — the theory-side chart

Reads `data/dao_summary.csv` and `data/institutional_conditions.csv`
(the hand-coded table of which DAOs check identity, separate finance
from governance, etc.).

Merges them by DAO, averages the metrics per DAO, and draws a bar chart
where each DAO is coloured by whether it has each institutional feature.

This is the closest thing to answering the actual research question. It's
kept intentionally simple and doesn't touch anything to do with fetching.

### 7.5 `investigate_aave.py` — the one-off Aave discovery

Written when we discovered `aave.eth` returned zero closed proposals.
Queries the API with a batch of candidate space ids (`aavedao.eth`,
`aavegov.eth`, etc.), reports which exist and how many closed proposals
each has. It picks the biggest one as the likely canonical space
(`aavedao.eth` with 948 closed proposals — that's what we now use in
`DAOS`).

Kept in the repo as a reproducible record of that decision.

### 7.6 `build_sampling_frame.py` — for the expanded study

Not part of the pilot pipeline; a separate one-off. Takes ~56 candidate
DAOs (48 from Pahari et al. (2026) plus 8 extras we care about), and
for each one:

1. Resolves the Snapshot space via the 5.4 batch query.
2. Counts its closed proposals via the 5.1 query.
3. Looks up the token's market cap on CoinGecko.
4. Looks up the DAO's treasury on DeFiLlama.
5. Applies a mechanical filter (must have ≥30 closed proposals) and a
   significance filter (must either be in Pahari's list or exceed a
   market-cap floor we set after seeing the distribution).

Writes `data/sampling_frame_2026-06.csv`.

## 8. Output files, one by one

### `data/dao_summary.csv` — one row per proposal
Columns: `dao, space_id, proposal_id, proposal_title, num_voters,
total_voting_power, gini_coefficient, top10_share, created` (created is
a UNIX timestamp). This is the file the paper's tables are built from.

### `data/dao_quarterly_metrics.csv` — one row per (DAO, quarter)
Columns: `dao, quarter, mean_gini, mean_top10_share, mean_voter_count,
proposal_count`. Quarter is a string like `"2024Q1"`. Used by the
time-series figures.

### `data/dao_governance_data.parquet` — one row per vote
The full 10.7M-row database. Kept as parquet because CSV would be 1.6 GB.
Not committed to git (in `.gitignore`).

### `data/raw/proposals_<DAO>.parquet` / `.csv` — per-DAO cache
Same columns as the summary CSV plus `end` (UNIX ts) and
`reported_votes` (Snapshot's own vote count for the proposal). Loaded on
`--use-cache` runs.

### `data/raw/votes_<DAO>.parquet` / `.csv` — per-DAO vote cache
Columns: `dao, space_id, proposal_id, voter, voting_power, choice,
vote_timestamp`. The raw fact table.

### `data/institutional_conditions.csv` — 7-row hand-coded table
One row per DAO in the pilot, with columns coding for institutional
features (identity mechanism, gov/finance separation, delegation, etc.).
Notable: Aave has no row because it was added after the coding was done.

### `data/sampling_frame_2026-06.csv` — 56-row sampling frame
Everything needed to decide which DAOs go into the expanded study:
Snapshot presence, proposal counts, market cap, treasury, and verdicts.

### `data/pahari_table1_candidates.txt` — 48-name list
Verbatim source: Pahari et al. (2026, arXiv:2604.25959) Table I. Text
file, one comma-separated block. Not machine-consumed; just a source
record.

### `outputs/integrity_report.txt` — self-consistency report
Written by `snapshot_pilot.py` at the end of every run.

- (a) Number of proposals fetched per DAO.
- (b) Any proposal whose fetched vote count is *exactly* 1000 (would be
  a red flag for silent truncation).
- (c) Any proposal where our fetched vote count differs from Snapshot's
  own reported `votes` count. (One Arbitrum proposal shows +4 — Snapshot
  under-counts, our fetch is more complete.)
- (d) Any proposal with zero fetched votes (excluded from metrics).

### `outputs/verification_report.txt` — the auditor's report
Written by `verify_run.py`. Four PASS/FAIL sections corresponding to
7.2's four checks.

### `outputs/dao_governance_pilot.png` — main comparison chart
Three horizontal bar panels, one per DAO: mean Gini, mean top-10 %,
mean voters per proposal.

### `outputs/quarterly_gini_by_dao.png` — Gini over time
One line per DAO across all calendar quarters observed.

### `outputs/quarterly_top10_by_dao.png` — top-10 over time
Same but for top-10 share.

### `outputs/gini_vs_top10_scatter.png` — the "dissociation" chart
One dot per DAO. Shows visually that Gini and top-10 don't tell the
same story — e.g. Arbitrum has extreme Gini but only 76% top-10 share
(power is concentrated across *many* big holders, not just ten); Lido
has the opposite.

### `outputs/institutional_conditions_chart.png` — institutional grouping
Bars coloured by institutional-design category, showing whether DAOs
with identity checks / gov-fin separation tend to have less
concentration.

### `outputs/fetch_log.txt` — last run's log
Full text log with per-proposal progress. Regenerated every run,
gitignored.

## 9. Design decisions you'll be asked about

A short list of "why did you do X and not Y" answers, since these often
come up.

### Why cursor pagination and not offset?
Snapshot caps offset pagination (`skip`) at 5000. Any DAO with more than
5000 closed proposals, or any proposal with more than 5000 votes, would
be *silently truncated* — no error, just missing rows. Cursor pagination
on `created_gte` has no such cap.

### Why `created_gte` (inclusive) and not `created_gt` (exclusive)?
If we used strict `created_gt`, any two records that share the same
`created` timestamp at a page boundary could get *skipped*. With `_gte`
plus id-based dedup, we get the boundary record on both pages, throw one
away, and lose nothing.

### Why per-DAO files rather than one big file?
So a crash — network or otherwise — mid-fetch doesn't cost every DAO
that came before it. The "resume" logic checks each DAO's file
individually and skips ones already saved.

### Why within-DAO partial checkpoints too?
Because Aave alone has 948 proposals × up to 50k votes each. Losing a
partial DAO's progress isn't cheap either. The `.partial.csv` files get
appended to after every proposal.

### Why parquet for the big files?
CSV of 10.7M votes is 1.6 GB. Parquet of the same data is 173 MB. The
downside is it's not human-readable — but you can always open it in
pandas / DuckDB.

### Why a separate `verify_run.py` script?
Because if the same code that produced the numbers also verifies them,
you're just testing whether the code agrees with itself. `verify_run.py`
implements every metric a *second* way and also cross-checks against
Snapshot's own totals — so a bug in the pipeline would have to be
mirrored in three other places to escape detection.

### Why isn't there any SQL / Etherscan / Dune?
Because Snapshot votes live off-chain in Snapshot's own database, not on
Ethereum, and Snapshot exposes them through GraphQL. There's no SQL
database to query and no on-chain transaction to look up.

### Why not use Snapshot's paid tier?
The public API is enough at 0.7 s / call. A full fetch takes about 4.5
hours end-to-end — fine as a one-off, especially with resume.

## 10. Interview cheat sheet — what you built, in six lines

1. A resumable pipeline that fetches every closed Snapshot proposal
   and every individual vote for 7 major DAOs (2,328 proposals,
   10.7M votes, ~173 MB parquet after dedup).
2. Two governance-concentration metrics computed per proposal (Gini,
   top-10 share), aggregated to (DAO, calendar quarter).
3. Cursor pagination (`created_gte` + id dedup) because Snapshot caps
   `skip` at 5000, which would silently drop rows on large DAOs.
4. Rate limiting (0.7 s) + up to 10 exponential-backoff retries on HTTP
   429 and transient errors.
5. A separate verification pass with independent metric implementations
   and cross-checks against Snapshot's own `scores_total`. All four
   checks currently PASS.
6. Findings so far: Gini and top-10 share dissociate (Arbitrum's Gini
   is 0.996 but its top-10 share is only 76.5%; Lido's Gini is 0.838
   but its top-10 share is 93.8%). Both are reported; the primary
   outcome measure is a pending decision.

## 11. Common terms you may have written but forgotten

| You said... | It means... |
|---|---|
| "The 1,000-vote cap" | Snapshot returns at most 1000 rows per page for votes. If you don't paginate, that's your ceiling. |
| "The 5000 skip cap" | Snapshot won't accept a `skip` parameter above 5000. |
| "created_gte cursor" | Our pagination scheme — see 9. |
| "vp" | Voting power (see vocabulary). |
| "scores_total" | Snapshot's own reported sum of vp across all votes on a proposal. |
| "Pahari's 48" | Pahari et al. (2026), arXiv:2604.25959, Table I — a published DAO sample we're aligning our expanded study with. |
| "The dissociation" | Gini and top-10 share pointing in different directions for the same DAO. |
| "The 4-check verifier" | `verify_run.py`. |
| "Institutional conditions" | Hand-coded features of each DAO's design (identity, gov/fin separation, etc.), in `institutional_conditions.csv`. |

---

*Written by Claude Code on 2026-06-12 to explain a codebase Claude Code
helped build. Kept next to METHODS.md and log.md so all three can be
diffed and updated together.*
