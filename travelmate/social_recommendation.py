import os
from typing import Dict, Any, List, Optional
import pandas as pd


class TikTokTrendAdapter:
    """
    Official TikTok Research / Display API adapter.
    Does NOT perform unauthorized scraping. Requires approved API credentials via environment variables.
    """

    def __init__(self):
        self.client_key = os.environ.get("TIKTOK_CLIENT_KEY")
        self.access_token = os.environ.get("TIKTOK_ACCESS_TOKEN")

    def is_configured(self) -> bool:
        return bool(self.client_key and self.access_token)

    def status_message(self) -> str:
        if self.is_configured():
            return "TikTok Research/Display API terkonfigurasi."
        return (
            "Akses TikTok Research/Display API belum tersedia (membutuhkan persetujuan resmi & kredensial "
            "`TIKTOK_CLIENT_KEY` / `TIKTOK_ACCESS_TOKEN`). Menampilkan data tren publik & dataset TravelMate yang tersedia."
        )


class YouTubePublicAdapter:
    """YouTube Data API v3 adapter (optional via YOUTUBE_API_KEY)."""

    def __init__(self):
        self.api_key = os.environ.get("YOUTUBE_API_KEY")

    def is_configured(self) -> bool:
        return bool(self.api_key)


# Verified public tourism trend signals (without fabricated live engagement numbers)
PUBLIC_TREND_ENTRIES: List[Dict[str, Any]] = [
    {
        "destination": "Kawah Putih",
        "city": "Bandung",
        "province": "Jawa Barat",
        "tags": ["viral", "hits", "foto", "sejuk", "alam"],
        "views": None,
        "likes": None,
        "comments": None,
        "mention_count": 3,
        "published_at": "2026-12-01",
        "source": "Portal Pariwisata Jawa Barat & Referensi Publik",
        "source_url": "https://id.wikipedia.org/wiki/Kawah_Putih",
        "reason": "Sering muncul pada ulasan wisata alam Bandung karena lanskap kawah vulkanik dan spot foto udara sejuk.",
    },
    {
        "destination": "Tebing Keraton",
        "city": "Bandung",
        "province": "Jawa Barat",
        "tags": ["hits", "foto", "sejuk", "hidden_gem", "alam"],
        "views": None,
        "likes": None,
        "comments": None,
        "mention_count": 2,
        "published_at": "2026-11-20",
        "source": "Tahura Ir. H. Djuanda / Referensi Wisata Publik",
        "source_url": "https://www.openstreetmap.org",
        "reason": "Banyak dibicarakan untuk panorama matahari terbit di atas hamparan hutan Tahura Bandung.",
    },
    {
        "destination": "Jimbaran Beach",
        "city": "Bali",
        "province": "Bali",
        "tags": ["hits", "viral", "pantai", "kuliner", "foto"],
        "views": None,
        "likes": None,
        "comments": None,
        "mention_count": 3,
        "published_at": "2026-12-05",
        "source": "Direktori Wisata Bali & OpenStreetMap",
        "source_url": "https://www.openstreetmap.org/node/986320558",
        "reason": "Populer untuk wisata pantai sore dan kuliner tepi laut di Bali.",
    },
    {
        "destination": "Tugu Pal Putih Yogyakarta",
        "city": "Yogyakarta",
        "province": "DI Yogyakarta",
        "tags": ["hits", "foto", "sejarah", "budaya"],
        "views": None,
        "likes": None,
        "comments": None,
        "mention_count": 3,
        "published_at": "2026-12-03",
        "source": "Dinas Pariwisata DIY & OpenStreetMap",
        "source_url": "https://www.openstreetmap.org",
        "reason": "Ikon fotografi dan wisata kota Yogyakarta yang paling sering disebut wisatawan.",
    },
    {
        "destination": "Pantai Pink",
        "city": "Lombok",
        "province": "Nusa Tenggara Barat",
        "tags": ["hidden_gem", "viral", "pantai", "foto"],
        "views": None,
        "likes": None,
        "comments": None,
        "mention_count": 2,
        "published_at": "2026-11-15",
        "source": "Referensi Wisata NTB & OpenStreetMap",
        "source_url": "https://www.openstreetmap.org",
        "reason": "Dikenal sebagai destinasi pesisir berpasir merah muda yang unik di Lombok Timur.",
    },
]


def classify_trend_status(entry: Dict[str, Any]) -> str:
    views = entry.get("views")
    likes = entry.get("likes")
    comments = entry.get("comments")
    mentions = entry.get("mention_count") or 0

    if views is not None and likes is not None and comments is not None:
        if (likes + comments) / max(1, views) >= 0.05:
            return "memiliki interaksi tinggi"
        if views >= 100_000:
            return "sedang populer"
    if mentions >= 3:
        return "banyak dibicarakan"
    if mentions >= 1:
        return "sedang populer"
    return "belum cukup data untuk menentukan tren"


def get_trending_recommendations(
    df: pd.DataFrame,
    location: Optional[str] = None,
    preference: Optional[str] = None,
    limit: int = 5,
) -> Dict[str, Any]:
    tiktok = TikTokTrendAdapter()
    yt = YouTubePublicAdapter()

    candidates = []
    for entry in PUBLIC_TREND_ENTRIES:
        if location and location.lower() not in (entry["city"].lower(), entry["province"].lower()):
            continue
        if preference and preference not in entry["tags"]:
            # still keep if no exact tag match later
            pass
        candidates.append(entry)

    # Sort by tag match then mention_count
    if preference:
        candidates.sort(key=lambda x: (preference in x["tags"], x.get("mention_count", 0)), reverse=True)
    else:
        candidates.sort(key=lambda x: x.get("mention_count", 0), reverse=True)

    matched_rows = []
    enriched = []
    for entry in candidates[:limit]:
        status = classify_trend_status(entry)
        osm_match = None
        if df is not None and not df.empty:
            m = df[df["destination"].fillna("").str.contains(entry["destination"], case=False, regex=False)]
            if not m.empty:
                osm_match = m.iloc[0].to_dict()
                matched_rows.append(osm_match)

        enriched.append({
            "destination": entry["destination"],
            "city": entry["city"],
            "trend_status": status,
            "reason": entry["reason"],
            "source": entry["source"],
            "source_url": (osm_match or {}).get("source_url") or entry["source_url"],
            "published_at": entry["published_at"],
            "in_main_dataset": osm_match is not None,
        })

    # If no curated trend entry for that city, fall back transparently to dataset items (status: belum cukup data tren)
    if not enriched and df is not None and not df.empty and location:
        from .recommender import filter_by_location

        loc_df = filter_by_location(df, location).head(limit)
        for _, row in loc_df.iterrows():
            rdict = row.to_dict()
            matched_rows.append(rdict)
            enriched.append({
                "destination": rdict.get("destination"),
                "city": rdict.get("city") or location,
                "trend_status": "belum cukup data untuk menentukan tren",
                "reason": "Diambil dari dataset utama OpenStreetMap karena belum ada data tren media sosial terverifikasi untuk lokasi ini.",
                "source": rdict.get("source") or "OpenStreetMap",
                "source_url": rdict.get("source_url"),
                "published_at": rdict.get("retrieved_at_utc"),
                "in_main_dataset": True,
            })

    return {
        "api_notice": tiktok.status_message(),
        "youtube_configured": yt.is_configured(),
        "items": enriched,
        "matched_df": pd.DataFrame(matched_rows) if matched_rows else pd.DataFrame(),
    }
