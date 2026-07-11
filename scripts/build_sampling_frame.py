"""
Build the sampling frame for the DAO governance study.

For each candidate, resolve its Snapshot space id (testing multiple
guesses), count its closed proposals, fetch follower count, then look up
its token market cap on CoinGecko and its treasury on DeFiLlama (where
listed). Apply the mechanical filter — closed proposals < 30 ⇒ fails —
and write a tidy CSV + print a sorted table.

Read-only with respect to the pipeline; writes only
``data/sampling_frame_<YYYY-MM>.csv``.
"""

import os
import sys
import time

import pandas as pd
import requests

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")

SNAPSHOT_API = "https://hub.snapshot.org/graphql"
COINGECKO_API = "https://api.coingecko.com/api/v3"
DEFILLAMA_API = "https://api.llama.fi"

# Polite sleeps between calls to each external service.
SLEEP_SNAPSHOT = 0.7
SLEEP_COINGECKO = 4.0  # free-tier rate limit: ~15 calls / min
SLEEP_DEFILLAMA = 0.5
MAX_RETRIES = 6
CLOSED_PROPOSALS_CAP_PAGES = 8  # cap counting at 8 * 1000 = 8000 proposals
MIN_CLOSED_PROPOSALS = 30

OUT_PATH = os.path.join(DATA_DIR, "sampling_frame_2026-06.csv")


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------
# Each entry: (display_name, [snapshot space-id guesses], coingecko_id,
# defillama_protocol_slug, pahari_rank, already_in_pilot)
# pahari_rank: 1..48 for DAOs in Pahari's Tables I/II; 0 otherwise.
CANDIDATES: list[tuple[str, list[str], str | None, str | None, int, bool]] = [
    # --- Pahari's 48 ---
    ("Uniswap",      ["uniswapgovernance.eth", "uniswap.eth"],                              "uniswap",                       "uniswap",         1,  True),
    ("ENS",          ["ens.eth"],                                                            "ethereum-name-service",         "ens-domains",     2,  True),
    ("Maker",        ["makerdao.eth", "maker.eth", "makerdaogov.eth"],                       "maker",                         "makerdao",        3,  False),
    ("Lido",         ["lido-snapshot.eth"],                                                  "lido-dao",                      "lido",            4,  True),
    ("Frax",         ["frax.eth", "fraxfinance.eth"],                                        "frax",                          "frax",            5,  False),
    ("Aave",         ["aavedao.eth"],                                                        "aave",                          "aave",            6,  True),
    ("Compound",     ["comp-vote.eth", "compound-finance.eth", "compoundgrants.eth"],        "compound-governance-token",     "compound",        7,  False),
    ("Radicle",      ["radworks.eth", "radicle.eth", "rad.eth"],                             "radicle",                       "radicle",         8,  False),
    ("0x Protocol (ZRX)", ["0xgov.eth", "zrxgov.eth", "0xgovernance.eth", "zrx.eth"],        "0x",                            "0x-protocol",     9,  False),
    ("Gitcoin",      ["gitcoindao.eth"],                                                     "gitcoin",                       "gitcoin",         10, True),
    ("Silo Finance", ["silo.eth", "silofinance.eth"],                                        "silo-finance",                  "silo-finance",    11, False),
    ("Lyra",         ["lyra.eth", "lyrafinance.eth"],                                        "lyra-finance",                  "lyra",            12, False),
    ("API3",         ["api3.eth", "api3dao.eth"],                                            "api3",                          "api3",            13, False),
    ("Ampleforth",   ["ampleforthgov.eth", "ampleforth.eth"],                                "ampleforth",                    "ampleforth",      14, False),
    ("Instadapp",    ["instadapp.eth", "instadapp-gov.eth"],                                 "instadapp",                     "instadapp",       15, False),
    ("Rari",         ["rari.eth", "raricapital.eth", "rari-capital.eth"],                    "rari-governance-token",         "rari-capital",    16, False),
    ("Nouns",        ["nounsdao.eth", "nouns.eth"],                                          None,                            None,              17, False),
    ("Curve",        ["curve.eth", "curvefinance.eth"],                                      "curve-dao-token",               "curve-finance",   18, False),
    ("Origin",       ["origin.eth", "originprotocol.eth"],                                   "origin-protocol",               "origin-protocol", 19, False),
    ("Hop",          ["hop.eth"],                                                            "hop-protocol",                  "hop-protocol",    20, False),
    ("Cryptex",      ["cryptex.eth", "cryptexfinance.eth"],                                  "cryptex-finance",               "cryptex-finance", 21, False),
    ("Angle",        ["angle.eth", "angleprotocol.eth"],                                     "angle-protocol",                "angle",           22, False),
    ("DxDAO",        ["dxdao.eth", "dxdao-gov.eth"],                                         "dxdao",                         "dxdao",           23, False),
    ("Nexus Mutual", ["nexusmutual.eth", "nexus.eth", "nxm.eth"],                            "nxm",                           "nexus-mutual",    24, False),
    ("Goldfinch",    ["goldfinch.eth", "goldfinchfinance.eth"],                              "goldfinch",                     "goldfinch",       25, False),
    ("ParagonsDAO",  ["paragonsdao.eth"],                                                    "paragonsdao",                   "paragonsdao",     26, False),
    ("Illuvium",     ["illuvium.eth", "illuviumdao.eth", "illuviumgame.eth"],                "illuvium",                      "illuvium",        27, False),
    ("SuperRare",    ["superrare.eth", "superraredao.eth"],                                  "superrare",                     "superrare",       28, False),
    ("Mantle",       ["mantledao.eth", "mantle.eth", "mantlenetwork.eth"],                   "mantle",                        "mantle",          29, False),
    ("ResearchHub",  ["researchhub.eth", "researchhubdao.eth"],                              "researchcoin",                  None,              30, False),
    ("Stargate",     ["stargatedao.eth", "stargate.eth", "stargatefinance.eth"],             "stargate-finance",              "stargate-finance",31, False),
    ("UMA",          ["uma.eth", "umaprotocol.eth", "uma-vote.eth"],                         "uma",                           "uma",             32, False),
    ("CoW Protocol", ["cow.eth", "cowprotocol.eth", "cowswap.eth", "cowgrants.eth"],         "cow-protocol",                  "cow-protocol",    33, False),
    ("Sturdy Finance", ["sturdy.eth", "sturdyfinance.eth"],                                  "sturdy-finance",                "sturdy-finance",  34, False),
    ("Euler",        ["euler.eth", "eulerdao.eth", "eulerfinance.eth"],                      "euler",                         "euler",           35, False),
    ("Safe",         ["safe.eth", "gnosis-safe.eth", "safedao.eth", "safe.snapshot.eth"],    "safe",                          "safe",            36, False),
    ("Tokenlon",     ["tokenlon.eth", "tokenlondao.eth"],                                    "tokenlon",                      "tokenlon",        37, False),
    ("Botto",        ["botto.eth", "bottodao.eth"],                                          "botto",                         "botto",           38, False),
    ("Balancer",     ["balancer.eth", "balancergovernance.eth", "balancerdao.eth"],          "balancer",                      "balancer",        39, False),
    ("Sushi",        ["sushigov.eth", "sushi.eth"],                                          "sushi",                         "sushi",           40, False),
    ("Gearbox",      ["gearbox.eth", "gearboxdao.eth"],                                      "gearbox",                       "gearbox",         41, False),
    ("Paraswap",     ["paraswapdao.eth", "paraswap.eth", "paraswapfoundation.eth", "paraswap-dao.eth"], "paraswap",            "paraswap",        42, False),
    ("Alchemix",     ["alchemix.eth", "alchemixdao.eth", "alc.eth"],                         "alchemix",                      "alchemix",        43, False),
    ("1inch",        ["1inch.eth", "oneinch.eth", "1inchgovernance.eth"],                    "1inch",                         "1inch-network",   44, False),
    ("Shutter",      ["shutter.eth", "shutterized.eth", "shutterdao.eth"],                   "shutter",                       "shutter",         45, False),
    ("Yearn",        ["ybaby.eth", "ygov.eth", "yearn.eth", "ycrv.eth"],                     "yearn-finance",                 "yearn-finance",   46, False),
    ("Shapeshift",   ["shapeshiftdao.eth", "shapeshift-dao.eth", "shapeshift.eth"],          "shapeshift-fox-token",          "shapeshift",      47, False),
    ("Decentraland", ["snapshot.dcl.eth", "decentraland.eth", "dcl.eth"],                    "decentraland",                  "decentraland",    48, False),
    # --- Non-Pahari pilot DAOs ---
    ("Arbitrum",     ["arbitrumfoundation.eth"],                                             "arbitrum",                      "arbitrum",        0,  True),
    ("Optimism",     ["opcollective.eth"],                                                   "optimism",                      "optimism",        0,  True),
    # --- Explicit non-Pahari additions ---
    ("Apecoin",      ["apecoin.eth", "apecoindao.eth", "apespace.eth"],                      "apecoin",                       "apecoin",         0,  False),
    ("GMX",          ["gmx.eth"],                                                            "gmx",                           "gmx",             0,  False),
    ("Aura",         ["aurafinance.eth", "aura.eth", "aurafinanceofficial.eth"],             "aura-finance",                  "aura",            0,  False),
    ("BanklessDAO",  ["bankless-vault.eth", "banklessdao.eth", "bankless-community.eth", "banklessvault.eth"], "bankless-dao", None,              0,  False),
    ("Proof of Humanity", ["poh.eth", "proofofhumanity.eth", "proof-of-humanity.eth"],       "proof-of-humanity",             None,              0,  False),
    ("VitaDAO",      ["vita.eth", "vitadao.eth", "vita-dao.eth", "molecule.snapshot.eth", "vitascience.eth"], "vita-token",   "vitadao",         0,  False),
]


# ---------------------------------------------------------------------------
# Network helpers
# ---------------------------------------------------------------------------

def _get_json(url: str, sleep: float, params: dict | None = None) -> dict | None:
    """GET with retry+backoff. Returns parsed JSON or None on permanent failure."""
    last_err: object = None
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(url, params=params, timeout=30,
                             headers={"User-Agent": "dao-governance-pilot/1.0"})
            if r.status_code == 404:
                return None
            if r.status_code == 429:
                wait = min((2 ** attempt) + 1, 30)
                print(f"      [429] backing off {wait}s")
                time.sleep(wait)
                continue
            r.raise_for_status()
            time.sleep(sleep)
            return r.json()
        except (requests.RequestException, ValueError) as e:
            last_err = e
            wait = min((2 ** attempt) + 1, 30)
            time.sleep(wait)
    print(f"      [permanent fail] {url}: {last_err}")
    return None


def _gql(query: str, variables: dict) -> dict | None:
    last_err: object = None
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.post(SNAPSHOT_API, json={"query": query, "variables": variables},
                              timeout=60)
            if r.status_code == 429:
                time.sleep(min((2 ** attempt) + 1, 30))
                continue
            r.raise_for_status()
            data = r.json()
            if "errors" in data:
                last_err = data["errors"]
                time.sleep(min((2 ** attempt) + 1, 30))
                continue
            time.sleep(SLEEP_SNAPSHOT)
            return data
        except (requests.RequestException, ValueError) as e:
            last_err = e
            time.sleep(min((2 ** attempt) + 1, 30))
    print(f"      [snapshot fail] {last_err}")
    return None


# ---------------------------------------------------------------------------
# Snapshot lookups
# ---------------------------------------------------------------------------

SPACES_BATCH = """
query ($ids: [String]!) {
  spaces(first: 100, where: { id_in: $ids }) {
    id
    name
    proposalsCount
    activeProposals
    followersCount
  }
}
"""

CLOSED_PROPOSALS_PAGE = """
query ($space: String!, $cursor: Int!) {
  proposals(
    first: 1000
    where: { space: $space, state: "closed", created_gte: $cursor }
    orderBy: "created"
    orderDirection: asc
  ) {
    id
    created
  }
}
"""


def resolve_snapshot_space(space_candidates: list[str]) -> dict | None:
    """Among candidate ids, return the existing space with the most proposals."""
    data = _gql(SPACES_BATCH, {"ids": space_candidates})
    if data is None:
        return None
    spaces = (data.get("data") or {}).get("spaces") or []
    if not spaces:
        return None
    spaces.sort(key=lambda s: -(s.get("proposalsCount") or 0))
    return spaces[0]


def count_closed_proposals(space_id: str) -> tuple[int, bool]:
    """Return (count, hit_cap). Caps at CLOSED_PROPOSALS_CAP_PAGES * 1000."""
    seen: set[str] = set()
    cursor = 0
    for _ in range(CLOSED_PROPOSALS_CAP_PAGES):
        data = _gql(CLOSED_PROPOSALS_PAGE, {"space": space_id, "cursor": cursor})
        if data is None:
            return len(seen), True
        page = (data.get("data") or {}).get("proposals") or []
        if not page:
            return len(seen), False
        new = 0
        for p in page:
            if p["id"] not in seen:
                seen.add(p["id"])
                new += 1
        if len(page) < 1000:
            return len(seen), False
        if new == 0:
            return len(seen), False
        cursor = page[-1]["created"]
    return len(seen), True


# ---------------------------------------------------------------------------
# CoinGecko and DeFiLlama lookups
# ---------------------------------------------------------------------------

def lookup_coingecko_market_cap(coingecko_id: str | None) -> float | None:
    if not coingecko_id:
        return None
    url = f"{COINGECKO_API}/coins/{coingecko_id}"
    params = {
        "localization": "false",
        "tickers": "false",
        "community_data": "false",
        "developer_data": "false",
        "sparkline": "false",
    }
    data = _get_json(url, SLEEP_COINGECKO, params=params)
    if not data:
        return None
    md = data.get("market_data") or {}
    mc = md.get("market_cap") or {}
    val = mc.get("usd")
    return float(val) if val is not None else None


def lookup_defillama_treasury(slug: str | None) -> float | None:
    """Try the /treasury/{slug} endpoint; fall back to /protocol treasury field."""
    if not slug:
        return None
    treasury_url = f"{DEFILLAMA_API}/treasury/{slug}"
    data = _get_json(treasury_url, SLEEP_DEFILLAMA)
    if data and isinstance(data, dict):
        tvl_arr = data.get("tvl")
        if isinstance(tvl_arr, list) and tvl_arr:
            last = tvl_arr[-1]
            if isinstance(last, dict):
                v = last.get("totalLiquidityUSD") or last.get("tvl")
                if v is not None:
                    return float(v)
        # Or look for currentChainTvls / sum
        cct = data.get("currentChainTvls")
        if isinstance(cct, dict):
            total = sum(float(v or 0) for v in cct.values() if isinstance(v, (int, float)))
            if total:
                return total
    return None


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def mechanical_verdict(closed_count: int, space_id: str | None) -> str:
    if not space_id:
        return "fails: no Snapshot space found"
    if closed_count >= MIN_CLOSED_PROPOSALS:
        return "qualifies"
    if closed_count == MIN_CLOSED_PROPOSALS - 1:
        return f"borderline — recheck at data freeze ({closed_count}/{MIN_CLOSED_PROPOSALS})"
    return f"fails: <{MIN_CLOSED_PROPOSALS} closed proposals ({closed_count})"


def significance_verdict(
    in_pahari48: bool, market_cap_usd: float | None,
    mkt_cap_floor: float | None,
) -> str:
    """Second-layer verdict.
    Pahari DAOs always pass; non-Pahari pass iff their token market cap is at
    or above a floor the user sets after seeing the distribution.
    """
    if in_pahari48:
        return "pass (in Pahari 48)"
    if mkt_cap_floor is None:
        return "pending: floor not set"
    if market_cap_usd is None:
        return "fails: no market cap available"
    if market_cap_usd >= mkt_cap_floor:
        return f"pass (mkt cap >= ${mkt_cap_floor:,.0f})"
    return f"fails: mkt cap below floor (${market_cap_usd:,.0f})"


def combined_verdict(mech: str, sig: str) -> str:
    if mech.startswith("fails") or mech.startswith("borderline"):
        return mech
    # mech == "qualifies"
    if sig.startswith("pass"):
        return "QUALIFIES"
    if sig.startswith("pending"):
        return "pending floor"
    return f"fails: {sig.removeprefix('fails: ')}"


# ---------------------------------------------------------------------------
# VitaDAO discovery — Snapshot doesn't support id substring filters, so we
# pull the top N spaces by followers and grep client-side.
# ---------------------------------------------------------------------------

SPACES_PAGE = """
query ($first: Int!, $skip: Int!) {
  spaces(first: $first, skip: $skip, orderBy: "followersCount", orderDirection: desc) {
    id
    name
    proposalsCount
    followersCount
  }
}
"""


def search_vita_molecule_spaces() -> list[dict]:
    """Return spaces whose id or name contains 'vita' or 'molecule' (CI)."""
    import re
    pat = re.compile(r"vita|molecule", re.IGNORECASE)
    hits: list[dict] = []
    for skip in (0, 1000, 2000, 3000, 4000):
        data = _gql(SPACES_PAGE, {"first": 1000, "skip": skip})
        if data is None:
            break
        page = (data.get("data") or {}).get("spaces") or []
        if not page:
            break
        for s in page:
            if pat.search(s["id"] or "") or pat.search(s.get("name") or ""):
                hits.append(s)
        if len(page) < 1000:
            break
    return hits


def _override_vitadao(row: dict) -> dict:
    """If the canonical VitaDAO candidates all missed, search Snapshot for
    spaces matching vita/molecule and adopt the best match."""
    if row["name"] != "VitaDAO" or row["snapshot_space"] != "(none)":
        return row
    print("\n[VitaDAO follow-up] canonical guesses missed — searching "
          "Snapshot spaces for 'vita' / 'molecule' patterns ...")
    hits = search_vita_molecule_spaces()
    if not hits:
        print("  no matching spaces found in top 5000 by followers.")
        return row
    hits.sort(key=lambda s: -(s.get("proposalsCount") or 0))
    print(f"  {len(hits)} matching space(s) found:")
    for s in hits:
        print(f"    {s['id']:<40} name='{s.get('name','')[:40]}' "
              f"proposals={s.get('proposalsCount')} followers={s.get('followersCount')}")
    best = hits[0]
    sid = best["id"]
    if (best.get("proposalsCount") or 0) == 0:
        print(f"  best match {sid} has 0 proposals; leaving as (none).")
        return row
    closed, capped = count_closed_proposals(sid)
    row["snapshot_space"] = sid
    row["snapshot_followers"] = best.get("followersCount") or 0
    row["closed_proposals"] = closed
    row["closed_proposals_capped"] = capped
    row["mechanical_verdict"] = mechanical_verdict(closed, sid)
    print(f"  adopted {sid}: closed={closed}{' (capped)' if capped else ''}, "
          f"verdict={row['mechanical_verdict']}")
    return row


def main() -> None:
    print("=" * 72)
    print("  Sampling frame build")
    print(f"  candidates: {len(CANDIDATES)}")
    print(f"  filter:    closed proposals >= {MIN_CLOSED_PROPOSALS}")
    print("=" * 72)

    rows: list[dict] = []
    for name, space_candidates, cg_id, dl_slug, pahari_rank, in_pilot in CANDIDATES:
        print(f"\n--- {name} ---")
        space = resolve_snapshot_space(space_candidates)
        if space is None:
            print(f"  snapshot: NO MATCH among {space_candidates}")
            space_id = None
            followers = 0
            proposals_count = 0
            closed = 0
            capped = False
        else:
            space_id = space["id"]
            followers = space.get("followersCount") or 0
            proposals_count = space.get("proposalsCount") or 0
            print(f"  snapshot: {space_id}  followers={followers}  total_proposals={proposals_count}")
            if proposals_count == 0:
                closed, capped = 0, False
            else:
                closed, capped = count_closed_proposals(space_id)
                tag = " (capped)" if capped else ""
                print(f"  closed proposals: {closed}{tag}")

        mc = lookup_coingecko_market_cap(cg_id)
        if mc is not None:
            print(f"  market cap (coingecko {cg_id}): ${mc:,.0f}")
        elif cg_id:
            print(f"  market cap (coingecko {cg_id}): not found")
        else:
            print(f"  market cap: (no coingecko id)")

        treasury = lookup_defillama_treasury(dl_slug)
        if treasury is not None:
            print(f"  treasury (defillama {dl_slug}): ${treasury:,.0f}")
        elif dl_slug:
            print(f"  treasury (defillama {dl_slug}): not listed")
        else:
            print(f"  treasury: (no defillama slug)")

        in_pahari48 = pahari_rank > 0
        mech = mechanical_verdict(closed, space_id)
        sig = significance_verdict(in_pahari48, mc, mkt_cap_floor=None)
        comb = combined_verdict(mech, sig)
        print(f"  mechanical: {mech}")
        print(f"  significance: {sig}")
        print(f"  combined:   {comb}")

        rows.append({
            "name": name,
            "snapshot_space": space_id or "(none)",
            "snapshot_followers": followers,
            "closed_proposals": closed,
            "closed_proposals_capped": capped,
            "coingecko_id": cg_id or "",
            "market_cap_usd": mc,
            "defillama_slug": dl_slug or "",
            "treasury_usd": treasury,
            "on_chain_native": "",  # left for manual coding; not derivable mechanically
            "pahari_rank": pahari_rank if pahari_rank > 0 else "",
            "in_pahari48": in_pahari48,
            "in_pilot": in_pilot,
            "mechanical_verdict": mech,
            "significance_verdict": sig,
            "combined_verdict": comb,
        })

    # VitaDAO follow-up (in-place row replacement if missed initially)
    for i, row in enumerate(rows):
        if row["name"] == "VitaDAO":
            rows[i] = _override_vitadao(row)
            # Recompute verdicts after possible space adoption.
            rows[i]["mechanical_verdict"] = mechanical_verdict(
                rows[i]["closed_proposals"], rows[i]["snapshot_space"]
                if rows[i]["snapshot_space"] != "(none)" else None
            )
            rows[i]["significance_verdict"] = significance_verdict(
                rows[i]["in_pahari48"], rows[i]["market_cap_usd"], None
            )
            rows[i]["combined_verdict"] = combined_verdict(
                rows[i]["mechanical_verdict"], rows[i]["significance_verdict"]
            )

    df = pd.DataFrame(rows).sort_values("closed_proposals", ascending=False)
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"\nWrote {OUT_PATH}  ({len(df)} rows)")

    # ----- Console table -----
    print("\n" + "=" * 130)
    print("  Sampling frame — sorted by closed_proposals (desc)")
    print("=" * 130)
    print(f"  {'name':<22} {'snapshot_space':<28} {'closed':>7} "
          f"{'mkt_cap_usd':>16} {'P48':>4} {'pilot':>5}  verdict")
    print("  " + "-" * 128)
    for _, r in df.iterrows():
        mc_str = f"${r['market_cap_usd']:>14,.0f}" if r["market_cap_usd"] is not None else f"{'n/a':>16}"
        cap = "*" if r["closed_proposals_capped"] else " "
        p48 = "yes" if r["in_pahari48"] else " no"
        pilot = "yes" if r["in_pilot"] else " no"
        print(f"  {r['name']:<22} {r['snapshot_space']:<28} {r['closed_proposals']:>6}{cap} "
              f"{mc_str} {p48:>4} {pilot:>5}  {r['combined_verdict']}")
    print(f"  (* = closed-proposal count capped at {CLOSED_PROPOSALS_CAP_PAGES * 1000})")

    # ----- Verdict tallies -----
    print("\n" + "=" * 130)
    print("  Verdict counts")
    print("=" * 130)
    mech_counts = df["mechanical_verdict"].apply(
        lambda v: "qualifies" if v == "qualifies"
        else ("borderline" if v.startswith("borderline") else v)
    ).value_counts()
    print("  Mechanical (closed proposals filter):")
    for v, c in mech_counts.items():
        print(f"    {c:>3}  {v}")

    print("\n  Combined (mechanical + significance) — significance floor NOT YET SET:")
    comb_counts = df["combined_verdict"].apply(
        lambda v: "QUALIFIES" if v == "QUALIFIES"
        else ("pending floor" if v == "pending floor"
              else ("borderline" if v.startswith("borderline") else v))
    ).value_counts()
    for v, c in comb_counts.items():
        print(f"    {c:>3}  {v}")

    # ----- Market-cap distribution of mechanical qualifiers (the pool that the
    # significance floor will operate over) -----
    print("\n" + "=" * 130)
    print("  Market-cap distribution — mechanical qualifiers, non-Pahari48")
    print("  (these are the only rows whose verdict changes with the floor)")
    print("=" * 130)
    pool = df[
        (df["mechanical_verdict"] == "qualifies") & (~df["in_pahari48"])
    ].copy()
    pool["mkt_cap_sort"] = pool["market_cap_usd"].fillna(-1)
    pool = pool.sort_values("mkt_cap_sort", ascending=False)
    print(f"  {'name':<22} {'snapshot_space':<28} "
          f"{'closed':>7} {'mkt_cap_usd':>18}")
    print("  " + "-" * 80)
    for _, r in pool.iterrows():
        mc = r["market_cap_usd"]
        mc_str = f"${mc:>16,.0f}" if mc is not None else f"{'n/a':>18}"
        print(f"  {r['name']:<22} {r['snapshot_space']:<28} "
              f"{r['closed_proposals']:>7} {mc_str}")
    print(f"  ({len(pool)} non-Pahari mechanical qualifiers in the pool)")

    # ----- Also list non-Pahari with no market cap so the user knows which
    # will fail any floor by default -----
    no_mc = df[
        (df["mechanical_verdict"] == "qualifies")
        & (~df["in_pahari48"])
        & (df["market_cap_usd"].isna())
    ]
    if not no_mc.empty:
        print(f"\n  WARNING: {len(no_mc)} non-Pahari qualifier(s) have NO market cap data — "
              f"they will fail any non-None floor:")
        for _, r in no_mc.iterrows():
            print(f"    {r['name']} ({r['snapshot_space']})")

    print("=" * 130)


if __name__ == "__main__":
    main()
