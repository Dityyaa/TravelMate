import os
import re
import difflib
from typing import List, Optional, Dict, Any, Tuple
import pandas as pd

from .config import CATEGORY_SYNONYMS, CITY_ALIASES, CITY_BBOXES, DATA_CLEAN_PATH

MISSING_INFO_TEXT = "Informasi belum tersedia"


def load_destinations_df(path: str = DATA_CLEAN_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _parse_numeric_fee(val: Any) -> Optional[int]:
    if pd.isna(val):
        return None
    s = str(val).strip().lower()
    if s in ("no", "free", "gratis", "0", "0.0"):
        return 0
    digits = re.sub(r"[^\d]", "", s)
    if digits:
        return int(digits)
    return None


def filter_by_location(df: pd.DataFrame, location: Optional[str]) -> pd.DataFrame:
    if df.empty or not location:
        return df
    canonical = CITY_ALIASES.get(location.lower(), location)
    text_mask = (
        df["city"].fillna("").str.contains(canonical, case=False, regex=False)
        | df["province"].fillna("").str.contains(canonical, case=False, regex=False)
        | df["address"].fillna("").str.contains(canonical, case=False, regex=False)
        | df["destination"].fillna("").str.contains(canonical, case=False, regex=False)
    )
    if canonical in CITY_BBOXES and {"latitude", "longitude"}.issubset(df.columns):
        s, w, n, e = CITY_BBOXES[canonical]
        geo_mask = df["latitude"].between(s, n) & df["longitude"].between(w, e)
        return df[text_mask | geo_mask]
    return df[text_mask]


def filter_by_single_category(df: pd.DataFrame, category: str) -> pd.DataFrame:
    if df.empty or not category:
        return df
    cat = category.lower()
    terms = CATEGORY_SYNONYMS.get(cat, [cat])
    cat_s = df["category"].fillna("").str.lower()
    desc_s = df["description"].fillna("").str.lower()
    dest_s = df["destination"].fillna("").str.lower()
    mask = pd.Series(False, index=df.index)
    for term in terms:
        mask = mask | cat_s.str.contains(term, regex=False) | desc_s.str.contains(term, regex=False) | dest_s.str.contains(term, regex=False)
    return df[mask]


def filter_by_budget(df: pd.DataFrame, budget: Optional[int]) -> pd.DataFrame:
    if df.empty or budget is None or "entrance_fee" not in df.columns:
        return df
    # Keep destinations whose known numeric entrance_fee fits budget OR fee is unknown (never drop valid OSM POIs blindly)
    def fits(val):
        num = _parse_numeric_fee(val)
        return True if num is None else (num <= budget)

    return df[df["entrance_fee"].apply(fits)]


def search_destinations(
    df: pd.DataFrame,
    location: Optional[str] = None,
    categories: Optional[List[str]] = None,
    keyword: Optional[str] = None,
    budget: Optional[int] = None,
    exclude: Optional[List[str]] = None,
    limit: int = 15,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    result = df.copy()

    if exclude:
        excl = {str(x).lower() for x in exclude}
        result = result[~result["destination"].fillna("").str.lower().isin(excl)]

    if location:
        result = filter_by_location(result, location)

    if budget is not None:
        result = filter_by_budget(result, budget)

    # Mix-category balanced round-robin selection when multiple categories are requested
    if categories:
        if len(categories) == 1:
            result = filter_by_single_category(result, categories[0])
        else:
            buckets = []
            for cat in categories:
                sub = filter_by_single_category(result, cat)
                if not sub.empty:
                    sub = sub.copy()
                    sub["_matched_cat"] = cat
                    buckets.append(sub)
            if buckets:
                picked_rows = []
                seen_names = set()
                max_len = max(len(b) for b in buckets)
                for idx in range(max_len):
                    for b in buckets:
                        if idx < len(b):
                            row = b.iloc[idx]
                            name_key = str(row["destination"]).lower()
                            if name_key not in seen_names:
                                seen_names.add(name_key)
                                picked_rows.append(row)
                result = pd.DataFrame(picked_rows)
            else:
                result = result.iloc[0:0]

    if keyword:
        kw = keyword.strip()
        kw_mask = (
            result["destination"].fillna("").str.contains(kw, case=False, regex=False)
            | result["description"].fillna("").str.contains(kw, case=False, regex=False)
            | result["address"].fillna("").str.contains(kw, case=False, regex=False)
        )
        exact = result[kw_mask]
        if not exact.empty:
            result = exact
        else:
            kw_low = kw.lower()
            scores = result["destination"].fillna("").str.lower().apply(
                lambda name: difflib.SequenceMatcher(None, kw_low, name).ratio()
            )
            result = result[scores >= 0.65].assign(_sim=scores[scores >= 0.65]).sort_values("_sim", ascending=False)

    if not result.empty:
        result = result.drop_duplicates(subset=["destination"])

    columns = [
        "destination", "category", "city", "province", "address",
        "opening_hours", "entrance_fee", "latitude", "longitude", "source_url",
    ]
    available = [c for c in columns if c in result.columns]
    return result[available].head(limit).reset_index(drop=True)


def format_destination_detail(row: pd.Series) -> str:
    def val(col):
        v = row.get(col)
        if v is None or pd.isna(v) or str(v).strip() == "":
            return MISSING_INFO_TEXT
        return str(v).strip()

    return (
        f"**{val('destination')}**\n"
        f"- Kategori: `{val('category')}`\n"
        f"- Kota / Provinsi: {val('city')}, {val('province')}\n"
        f"- Alamat: {val('address')}\n"
        f"- Jam Buka: {val('opening_hours')}\n"
        f"- Biaya Masuk: {val('entrance_fee')}\n"
        f"- Koordinat: {val('latitude')}, {val('longitude')}\n"
        f"- Sumber: {val('source_url')}"
    )


def recommend_with_preferences(
    df: pd.DataFrame,
    location: Optional[str] = None,
    categories: Optional[List[str]] = None,
    preferences: Optional[List[str]] = None,
    budget: Optional[int] = None,
    exclude: Optional[List[str]] = None,
    limit: int = 10,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Recommend destinations tailored to user preferences ('sejuk', 'relaksasi', 'tidak_ramai', 'worth_it', 'spot_foto')
    and return transparent reasons.
    """
    prefs = preferences or []
    eff_cats = list(categories or [])
    reasons: List[str] = []

    if not eff_cats:
        if "sejuk" in prefs or "relaksasi" in prefs:
            eff_cats = ["alam", "pegunungan"]
            reasons.append("Dipilih kategori `alam` & `pegunungan` karena sesuai kebutuhan suasana sejuk/relaksasi.")
        elif "spot_foto" in prefs:
            eff_cats = ["alam", "budaya", "pantai"]
            reasons.append("Dipilih kategori `alam`, `budaya`, dan `pantai` yang banyak memiliki titik pandang/spot foto.")

    res = search_destinations(
        df,
        location=location,
        categories=eff_cats or None,
        budget=budget,
        exclude=exclude,
        limit=max(limit * 2, 20),
    )
    if res.empty:
        return res, reasons

    if "tidak_ramai" in prefs:
        # Prefer nature_reserve, viewpoint, waterfall, camp_site over theme_park/zoo
        quiet_cats = {"nature_reserve", "viewpoint", "waterfall", "camp_site", "picnic_site", "peak", "hot_spring"}
        res = res.copy()
        res["_quiet_score"] = res["category"].fillna("").str.lower().apply(lambda c: 1 if c in quiet_cats else 0)
        res = res.sort_values("_quiet_score", ascending=False).drop(columns=["_quiet_score"])
        reasons.append("Diprioritaskan kategori alami/terbuka (`nature_reserve`, `viewpoint`, `waterfall`, `peak`) untuk menghindari keramaian taman hiburan.")

    if "worth_it" in prefs:
        res = res.copy()
        res["_info_score"] = (
            res["address"].notna().astype(int)
            + res["opening_hours"].notna().astype(int)
            + res["entrance_fee"].notna().astype(int)
        )
        res = res.sort_values("_info_score", ascending=False).drop(columns=["_info_score"])
        reasons.append("Diurutkan berdasarkan kelengkapan informasi destinasi di dataset (alamat, jam buka, tarif jika tersedia).")

    return res.head(limit).reset_index(drop=True), reasons
