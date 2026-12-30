import math
import difflib
from typing import Dict, List, Optional, Tuple
import pandas as pd

from .config import CATEGORY_SYNONYMS
from .recommender import search_destinations, MISSING_INFO_TEXT

ItineraryDict = Dict[int, List[Dict]]


def _rows_to_records(df: pd.DataFrame) -> List[Dict]:
    if df.empty:
        return []
    return df.to_dict(orient="records")


def create_itinerary(
    df: pd.DataFrame,
    location: Optional[str],
    days: int = 2,
    categories: Optional[List[str]] = None,
    budget: Optional[int] = None,
    exclude: Optional[List[str]] = None,
    per_day: int = 3,
) -> ItineraryDict:
    days = max(1, min(int(days), 7))
    needed = days * per_day
    candidates = search_destinations(
        df,
        location=location,
        categories=categories,
        budget=budget,
        exclude=exclude,
        limit=max(needed * 2, 30),
    )
    records = _rows_to_records(candidates)
    if not records:
        return {}

    itinerary: ItineraryDict = {d: [] for d in range(1, days + 1)}
    # Distribute sequentially from balanced (round-robin) category list so each day gets mixed categories
    idx = 0
    for slot_idx in range(per_day):
        for d in range(1, days + 1):
            if idx < len(records):
                itinerary[d].append(records[idx])
                idx += 1
    # Remove trailing empty days only if dataset truly had fewer items than days
    return {d: items for d, items in itinerary.items() if items}


def extend_itinerary(
    df: pd.DataFrame,
    itinerary: ItineraryDict,
    new_days: int,
    location: Optional[str],
    categories: Optional[List[str]] = None,
    budget: Optional[int] = None,
    exclude: Optional[List[str]] = None,
    per_day: int = 3,
) -> ItineraryDict:
    new_days = max(1, min(int(new_days), 7))
    updated = {d: list(items) for d, items in itinerary.items()}
    cur_days = max(updated.keys()) if updated else 0
    if new_days <= cur_days:
        return updated

    existing_names = [item["destination"] for items in updated.values() for item in items]
    all_exclude = list(set(exclude or []) | set(existing_names))
    extra_needed = (new_days - cur_days) * per_day
    candidates = search_destinations(
        df, location=location, categories=categories, budget=budget, exclude=all_exclude, limit=max(extra_needed * 2, 20)
    )
    records = _rows_to_records(candidates)
    idx = 0
    for d in range(cur_days + 1, new_days + 1):
        updated[d] = []
        for _ in range(per_day):
            if idx < len(records):
                updated[d].append(records[idx])
                idx += 1
    return {d: items for d, items in updated.items() if items}


def shorten_itinerary(itinerary: ItineraryDict, new_days: int) -> ItineraryDict:
    new_days = max(1, min(int(new_days), 7))
    return {d: list(items) for d, items in sorted(itinerary.items()) if d <= new_days}


def _item_matches_categories(item: Dict, categories: Optional[List[str]]) -> bool:
    if not categories:
        return True
    cat_val = str(item.get("category") or "").lower()
    desc_val = str(item.get("description") or "").lower()
    dest_val = str(item.get("destination") or "").lower()
    for cat in categories:
        terms = CATEGORY_SYNONYMS.get(cat.lower(), [cat.lower()])
        if any(t in cat_val or t in desc_val or t in dest_val for t in terms):
            return True
    return False


def set_destination_count(
    df: pd.DataFrame,
    itinerary: ItineraryDict,
    day_number: int,
    count: int,
    location: Optional[str] = None,
    categories: Optional[List[str]] = None,
    budget: Optional[int] = None,
    exclude: Optional[List[str]] = None,
) -> Tuple[ItineraryDict, Dict]:
    """
    Set exact destination count for `day_number` in active itinerary.
    - Preserves matching existing destinations on that day.
    - Trims excess if current > count.
    - Fetches additional non-duplicate destinations if current < count.
    - Leaves all other days completely untouched.
    - Never fabricates destinations if dataset has fewer than requested.
    """
    target_count = max(1, int(count))
    updated = {d: list(items) for d, items in itinerary.items()}
    if day_number not in updated:
        return updated, {"day": day_number, "requested": target_count, "actual": 0, "shortfall": target_count}

    current_items = updated[day_number]
    matching = [item for item in current_items if _item_matches_categories(item, categories)]

    if len(matching) >= target_count:
        updated[day_number] = matching[:target_count]
    else:
        needed = target_count - len(matching)
        all_itinerary_names = [
            item["destination"]
            for d, items in updated.items()
            for item in (matching if d == day_number else items)
        ]
        all_exclude = list(set(exclude or []) | set(all_itinerary_names))
        extra_df = search_destinations(
            df,
            location=location,
            categories=categories,
            budget=budget,
            exclude=all_exclude,
            limit=needed,
        )
        extra_records = _rows_to_records(extra_df)
        updated[day_number] = matching + extra_records[:needed]

    actual_count = len(updated[day_number])
    info = {
        "day": day_number,
        "requested": target_count,
        "actual": actual_count,
        "shortfall": max(0, target_count - actual_count),
    }
    return dict(sorted(updated.items())), info


def _item_key(item: Dict) -> str:
    oid = item.get("osm_id")
    if oid is not None and str(oid).strip():
        return str(oid).strip()
    return str(item.get("destination", "")).strip().lower()


def apply_category_quantity_constraint(
    df: pd.DataFrame,
    itinerary: ItineraryDict,
    day_number: Optional[int],
    category: str,
    requested_count: int,
    location: Optional[str] = None,
    budget: Optional[int] = None,
    exclude: Optional[List[str]] = None,
) -> Tuple[ItineraryDict, Dict]:
    """
    Apply a quantity constraint ONLY to `category` on `day_number` (or all days if None),
    while strictly preserving all destinations from other categories in their original order.
    """
    target_count = max(1, int(requested_count))
    updated = {d: list(items) for d, items in itinerary.items()}
    target_days = [day_number] if (day_number is not None and day_number in updated) else sorted(updated.keys())

    per_day_stats = {}
    for d in target_days:
        items = updated[d]
        kept_cat_items = []
        rebuilt = []
        seen_keys = set()

        for item in items:
            k = _item_key(item)
            if _item_matches_categories(item, [category]):
                if len(kept_cat_items) < target_count and k not in seen_keys:
                    kept_cat_items.append(item)
                    rebuilt.append(item)
                    seen_keys.add(k)
            else:
                if k not in seen_keys:
                    rebuilt.append(item)
                    seen_keys.add(k)

        if len(kept_cat_items) < target_count:
            needed = target_count - len(kept_cat_items)
            all_existing_names = [
                it["destination"] for day_items in updated.values() for it in day_items
            ]
            all_exclude = list(set(exclude or []) | set(all_existing_names))
            extra_df = search_destinations(
                df,
                location=location,
                categories=[category],
                budget=budget,
                exclude=all_exclude,
                limit=needed,
            )
            for rec in _rows_to_records(extra_df):
                rk = _item_key(rec)
                if rk not in seen_keys and len(kept_cat_items) < target_count:
                    kept_cat_items.append(rec)
                    rebuilt.append(rec)
                    seen_keys.add(rk)

        updated[d] = rebuilt
        per_day_stats[d] = {
            "requested": target_count,
            "actual_category_count": len(kept_cat_items),
            "shortfall": max(0, target_count - len(kept_cat_items)),
        }

    return dict(sorted(updated.items())), {"category": category, "days": per_day_stats}


def apply_each_category_limit(itinerary: ItineraryDict, count: int = 1) -> ItineraryDict:
    """Keep at most `count` destinations per category across each day while preserving order."""
    limit_per_cat = max(1, int(count))
    updated: ItineraryDict = {}
    for d in sorted(itinerary.keys()):
        cat_counts: Dict[str, int] = {}
        kept = []
        for item in itinerary[d]:
            cat_key = str(item.get("category") or "other").lower()
            cur = cat_counts.get(cat_key, 0)
            if cur < limit_per_cat:
                kept.append(item)
                cat_counts[cat_key] = cur + 1
        if kept:
            updated[d] = kept
    return updated


def apply_total_itinerary_limit(itinerary: ItineraryDict, total_count: int = 1) -> ItineraryDict:
    """Limit the entire itinerary to `total_count` destinations overall, preserving order."""
    limit = max(1, int(total_count))
    updated: ItineraryDict = {}
    taken = 0
    for d in sorted(itinerary.keys()):
        if taken >= limit:
            break
        day_items = []
        for item in itinerary[d]:
            if taken >= limit:
                break
            day_items.append(item)
            taken += 1
        if day_items:
            updated[d] = day_items
    return updated


def set_day_category(
    df: pd.DataFrame,
    itinerary: ItineraryDict,
    day_number: int,
    categories: List[str],
    location: Optional[str],
    budget: Optional[int] = None,
    exclude: Optional[List[str]] = None,
    per_day: Optional[int] = None,
) -> ItineraryDict:
    updated = {d: list(items) for d, items in itinerary.items()}
    existing_count = len(updated.get(day_number, []))
    target_limit = per_day if per_day is not None else (existing_count if existing_count > 0 else 3)
    other_names = [
        item["destination"]
        for d, items in updated.items()
        if d != day_number
        for item in items
    ]
    old_day_names = [item["destination"] for item in updated.get(day_number, [])]
    all_exclude = list(set(exclude or []) | set(other_names) | set(old_day_names))
    candidates = search_destinations(
        df, location=location, categories=categories, budget=budget, exclude=all_exclude, limit=target_limit
    )
    records = _rows_to_records(candidates)
    if not records:
        return updated
    updated[day_number] = records
    return dict(sorted(updated.items()))


def add_to_itinerary(
    df: pd.DataFrame,
    itinerary: ItineraryDict,
    location: Optional[str],
    count: int = 1,
    day_number: Optional[int] = None,
    categories: Optional[List[str]] = None,
    budget: Optional[int] = None,
    exclude: Optional[List[str]] = None,
    dest_name: Optional[str] = None,
) -> Tuple[ItineraryDict, List[str]]:
    updated = {d: list(items) for d, items in itinerary.items()}
    if not updated:
        updated = {1: []}
    existing_names = [item["destination"] for items in updated.values() for item in items]
    all_exclude = list(set(exclude or []) | set(existing_names))

    candidates = search_destinations(
        df,
        location=location,
        categories=categories,
        keyword=dest_name,
        budget=budget,
        exclude=all_exclude,
        limit=max(count, 1),
    )
    records = _rows_to_records(candidates)
    if not records:
        return updated, []

    target_day = day_number if (day_number and day_number in updated) else min(updated.keys())
    added = []
    for rec in records[:count]:
        updated[target_day].append(rec)
        added.append(rec["destination"])
    return updated, added


def remove_from_itinerary(itinerary: ItineraryDict, dest_name: str) -> Tuple[ItineraryDict, Optional[str]]:
    updated = {d: list(items) for d, items in itinerary.items()}
    target_low = dest_name.lower().strip()
    all_names = [item["destination"] for items in updated.values() for item in items]

    # Exact substring first, then fuzzy match
    matched_name = None
    for name in all_names:
        if target_low in name.lower():
            matched_name = name
            break
    if not matched_name and all_names:
        close = difflib.get_close_matches(dest_name, all_names, n=1, cutoff=0.55)
        if close:
            matched_name = close[0]

    if not matched_name:
        return updated, None

    for d in list(updated.keys()):
        updated[d] = [item for item in updated[d] if item["destination"] != matched_name]
    updated = {d: items for d, items in updated.items() if items}
    return updated, matched_name


def replace_in_itinerary(
    df: pd.DataFrame,
    itinerary: ItineraryDict,
    location: Optional[str],
    target_dest: Optional[str] = None,
    day_number: Optional[int] = None,
    categories: Optional[List[str]] = None,
    budget: Optional[int] = None,
    exclude: Optional[List[str]] = None,
) -> Tuple[ItineraryDict, List[str], List[str]]:
    updated = {d: list(items) for d, items in itinerary.items()}
    if not updated:
        return updated, [], []

    existing_names = [item["destination"] for items in updated.values() for item in items]
    all_exclude = list(set(exclude or []) | set(existing_names))

    # Case 1: Replace a whole day
    if day_number and day_number in updated and not target_dest:
        old_items = updated[day_number]
        need = max(1, len(old_items))
        candidates = search_destinations(
            df, location=location, categories=categories, budget=budget, exclude=all_exclude, limit=need
        )
        records = _rows_to_records(candidates)
        if not records:
            return updated, [], []
        updated[day_number] = records
        return updated, [x["destination"] for x in old_items], [x["destination"] for x in records]

    # Case 2: Replace last destination or named destination
    target_day = None
    target_idx = None
    if target_dest == "__LAST__":
        target_day = max(updated.keys())
        target_idx = len(updated[target_day]) - 1
    elif target_dest:
        t_low = target_dest.lower()
        for d, items in updated.items():
            for i, item in enumerate(items):
                if t_low in item["destination"].lower():
                    target_day, target_idx = d, i
                    break
            if target_day is not None:
                break

    if target_day is None or target_idx is None or target_idx < 0:
        return updated, [], []

    old_name = updated[target_day][target_idx]["destination"]
    candidates = search_destinations(
        df, location=location, categories=categories, budget=budget, exclude=all_exclude, limit=1
    )
    records = _rows_to_records(candidates)
    if not records:
        return updated, [], []
    updated[target_day][target_idx] = records[0]
    return updated, [old_name], [records[0]["destination"]]


def itinerary_to_dataframe(itinerary: ItineraryDict) -> pd.DataFrame:
    rows = []
    for d in sorted(itinerary.keys()):
        for item in itinerary[d]:
            row = dict(item)
            row["hari"] = f"Hari {d}"
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    cols = ["hari"] + [c for c in df.columns if c != "hari"]
    return df[cols]


def format_itinerary(itinerary: ItineraryDict, include_disclaimer: bool = True) -> str:
    if not itinerary:
        return "Itinerary masih kosong."
    lines = []
    for d in sorted(itinerary.keys()):
        dist_km = compute_day_distance_km(itinerary[d])
        dist_lbl = f" — Estimasi jarak antar titik: ~{dist_km:.1f} km" if dist_km > 0 else ""
        lines.append(f"**Hari {d}**{dist_lbl}:")
        for item in itinerary[d]:
            cat = item.get("category") or MISSING_INFO_TEXT
            fee = item.get("entrance_fee")
            fee_str = f" | Tiket: {fee}" if (fee is not None and not pd.isna(fee) and str(fee).strip() != "") else ""
            lines.append(f"- {item['destination']} (`{cat}`{fee_str})")
    if include_disclaimer:
        lines.append("\n_Catatan: Jarak dihitung menggunakan rumus Haversine (garis lurus antar koordinat OpenStreetMap), bukan jarak tempuh jalan raya._")
    return "\n".join(lines)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def compute_day_distance_km(items: List[Dict]) -> float:
    coords = [
        (float(it["latitude"]), float(it["longitude"]))
        for it in items
        if it.get("latitude") is not None and it.get("longitude") is not None
        and not pd.isna(it.get("latitude")) and not pd.isna(it.get("longitude"))
    ]
    if len(coords) < 2:
        return 0.0
    total = 0.0
    for i in range(len(coords) - 1):
        total += haversine_km(coords[i][0], coords[i][1], coords[i + 1][0], coords[i + 1][1])
    return round(total, 2)


def optimize_itinerary_route(itinerary: ItineraryDict) -> Tuple[ItineraryDict, Dict[int, float]]:
    """Reorder destinations within each day using Nearest-Neighbor Haversine heuristic."""
    optimized: ItineraryDict = {}
    day_distances: Dict[int, float] = {}
    for d in sorted(itinerary.keys()):
        items = list(itinerary[d])
        if len(items) <= 2:
            optimized[d] = items
            day_distances[d] = compute_day_distance_km(items)
            continue

        remaining = list(items)
        ordered = [remaining.pop(0)]
        while remaining:
            cur = ordered[-1]
            c_lat, c_lon = cur.get("latitude"), cur.get("longitude")
            if c_lat is None or c_lon is None or pd.isna(c_lat) or pd.isna(c_lon):
                ordered.append(remaining.pop(0))
                continue
            best_idx = 0
            best_dist = float("inf")
            for idx, cand in enumerate(remaining):
                k_lat, k_lon = cand.get("latitude"), cand.get("longitude")
                if k_lat is None or k_lon is None or pd.isna(k_lat) or pd.isna(k_lon):
                    continue
                dist = haversine_km(float(c_lat), float(c_lon), float(k_lat), float(k_lon))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            ordered.append(remaining.pop(best_idx))

        optimized[d] = ordered
        day_distances[d] = compute_day_distance_km(ordered)
    return optimized, day_distances
