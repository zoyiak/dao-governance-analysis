"""
Quick investigation: which Snapshot spaces relate to 'aave', and how many
closed proposals do they have? Used to settle whether 'aave.eth' returning
0 closed proposals is the right space, or whether Aave moved.

Read-only — does not modify pipeline data or files.
"""

import sys
import time
import requests

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

SNAPSHOT_API = "https://hub.snapshot.org/graphql"
REQUEST_SLEEP = 0.7

CANDIDATES = [
    "aave.eth",
    "aavedao.eth",
    "aavegov.eth",
    "aavedaogov.eth",
    "aave-grants.eth",
    "aave-bgd.eth",
    "aavegrantsdao.eth",
    "snapshot.aave.eth",
    "aave-onboarding.eth",
    "aave.snapshot.eth",
    "aaveatm.eth",
    "aave-v3-improvement-proposals.eth",
    "aavechan.eth",
]


def gql(query, variables=None):
    payload = {"query": query, "variables": variables or {}}
    for attempt in range(5):
        try:
            r = requests.post(SNAPSHOT_API, json=payload, timeout=60)
            if r.status_code == 429:
                time.sleep((2 ** attempt) + 1)
                continue
            r.raise_for_status()
            d = r.json()
            if "errors" in d:
                print(f"  [graphql errors] {d['errors']}", file=sys.stderr)
                time.sleep((2 ** attempt) + 1)
                continue
            time.sleep(REQUEST_SLEEP)
            return d
        except (requests.RequestException, ValueError) as e:
            print(f"  [error] {e}; retrying", file=sys.stderr)
            time.sleep((2 ** attempt) + 1)
    raise RuntimeError("GraphQL call exhausted retries")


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

# Free-text search via the `where: { id_in: ... }` is bounded. To find any
# space containing 'aave' in its id we can also fetch a page of spaces and
# filter — Snapshot supports `where: { id: ... }` exact match but not a
# substring filter on `id`. The candidates list above covers known names.

CLOSED_PROPOSAL_COUNT_PAGE = """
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


def count_closed_proposals(space_id: str, max_pages: int = 6) -> tuple[int, bool]:
    """Returns (count_so_far, hit_cap). Caps at ~6000 to bound time."""
    seen = set()
    cursor = 0
    for _ in range(max_pages):
        data = gql(CLOSED_PROPOSAL_COUNT_PAGE,
                   {"space": space_id, "cursor": cursor})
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


def main():
    print("=" * 60)
    print("  Aave space investigation")
    print(f"  candidates: {len(CANDIDATES)}")
    print("=" * 60)

    data = gql(SPACES_BATCH, {"ids": CANDIDATES})
    spaces = (data.get("data") or {}).get("spaces") or []
    found_ids = {s["id"] for s in spaces}
    missing = [c for c in CANDIDATES if c not in found_ids]

    print(f"\nFound {len(spaces)} space(s); {len(missing)} candidate ids do not exist on Snapshot.")
    if missing:
        print(f"  not-found: {', '.join(missing)}")

    if not spaces:
        print("\nNo candidate spaces exist. Aave appears to have no Snapshot presence under any of these IDs.")
        return

    print(f"\n{'space id':<40} {'name':<35} {'proposals':>9} {'active':>7} {'followers':>9}")
    print("-" * 105)
    spaces_sorted = sorted(spaces, key=lambda s: -(s.get("proposalsCount") or 0))
    for s in spaces_sorted:
        name = (s.get("name") or "")[:34]
        pc = s.get("proposalsCount") or 0
        ap = s.get("activeProposals") or 0
        fc = s.get("followersCount") or 0
        print(f"{s['id']:<40} {name:<35} {pc:>9} {ap:>7} {fc:>9}")

    print("\nClosed-proposal counts (paginated, capped at 6 pages = 6000):")
    print("-" * 60)
    results = []
    for s in spaces_sorted:
        sid = s["id"]
        if (s.get("proposalsCount") or 0) == 0:
            print(f"  {sid:<40} closed=0 (no proposals at all)")
            results.append((sid, 0, False))
            continue
        try:
            n, capped = count_closed_proposals(sid)
            tag = " (capped)" if capped else ""
            print(f"  {sid:<40} closed={n}{tag}")
            results.append((sid, n, capped))
        except Exception as e:
            print(f"  {sid:<40} ERROR: {e}")

    # Recommendation
    print("\n" + "=" * 60)
    print("RECOMMENDATION")
    print("=" * 60)
    nonzero = [(sid, n, c) for sid, n, c in results if n > 0]
    if not nonzero:
        print("  No Aave-related space has any closed proposals. Exclude Aave.")
        return
    # Largest one is probably the canonical governance space
    nonzero.sort(key=lambda x: -x[1])
    top_sid, top_n, top_capped = nonzero[0]
    print(f"  Most-likely canonical Aave space: {top_sid}  (closed >= {top_n}{' (capped)' if top_capped else ''})")
    if len(nonzero) > 1:
        print(f"  Other Aave-related spaces with closed proposals:")
        for sid, n, c in nonzero[1:]:
            print(f"    {sid}  closed >= {n}{' (capped)' if c else ''}")
        print(f"  Caller decides if more than one needs to be ingested.")


if __name__ == "__main__":
    main()
