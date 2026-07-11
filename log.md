# Research Log — DAO Governance Analysis

## 2026-06-10
- Created branch fix/pagination to correct two data biases in snapshot_pilot.py:
  1,000-vote cap per proposal and 5-proposal limit per DAO. Old (biased) outputs
  archived in data/archive_old and outputs/archive_old.
- Decision: Aave (aave.eth) included in config. Pilot intended as 7 DAOs.
- Rule set in Claude Code: no git push / nothing published without explicit
  instruction. All work stays local until paper submission.
- Code changes implemented via Claude Code under my direction from a written
  spec. Crash recovery added mid-run: per-DAO incremental saves + resume.

## 2026-06-11
- Full-history fetch completed (~4.5 hrs): 1,380 proposals, 7,553,081 votes
  (post-dedup) across 6 DAOs. Data collection date: 2026-06-10/11.
  (Superseded — final total 2,328 proposals / 7 DAOs after Aave inclusion.)
- Aave returned 0 proposals — space ID issue; under investigation, max 15 min.
  If unresolved: proceed with 6 DAOs, exclusion documented here and in METHODS.md.
- RESULT: Gitcoin–ENS anomaly CONFIRMED on full history (Gini 0.987 vs 0.894;
  top-10 share 93.7% vs 73.1%; comparable voter scales ~1,164 vs ~1,357).
- FINDING: Gini and top-10 share dissociate (Arbitrum: Gini 0.996 / top-10
  76.5%; Lido: Gini 0.838 / top-10 93.8%). Gini inflated mechanically by voter
  count. Primary outcome measure decision pending; both reported meanwhile.
- Participation-inversion pattern from old pilot judged metric-dependent
  (artifact of Gini mechanics) — demoted from claims.
- Top-10 share shows bimodal structure (73–77% vs 94% clusters); Gini shows a
  continuum. Relevant to crisp vs fuzzy QCA calibration — decide at n=25–30.
- Storage: raw data (~1.2 GB) excluded from git via .gitignore; fully
  regenerable via `python scripts/snapshot_pilot.py`.
- Verification pass run (independent Gini reimplementation, scores_total
  cross-check on 30 proposals, structural assertions, aggregation recheck):
  all four checks PASS (see outputs/verification_report.txt).