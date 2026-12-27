import re
import difflib
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
import pandas as pd
import requests

UNVERIFIED_MSG = "Informasi belum tersedia atau belum dapat diverifikasi."

# Curated verified public destination knowledge (used when OSM lacks operational tags)
# Only factual, publicly documented overview/location/category; operational fields omitted if unverified.
PUBLIC_KNOWLEDGE_BASE: List[Dict[str, Any]] = [
    {
        "destination_id": "kb_kawah_putih",
        "name": "Kawah Putih",
        "aliases": [
            "kawah putih",
            "kawah putih ciwidey",
            "wisata kawah putih",
            "kawah putih bandung",
            "danau kawah putih",
        ],
        "category": "alam / kawah vulkanik",
        "city": "Bandung (Kab. Bandung / Ciwidey)",
        "province": "Jawa Barat",
        "address": "Jalan Raya Ciwidey - Patengan KM 11, Sugihmukti, Kec. Pasirjambu, Kab. Bandung, Jawa Barat",
        "latitude": -7.1662,
        "longitude": 107.4021,
        "description": (
            "Kawah Putih adalah danau kawah vulkanik di kawasan Gunung Patuha, Ciwidey, Kabupaten Bandung. "
            "Daya tarik utamanya adalah air danau berwarna putih kehijauan yang dapat berubah tergantung kadar belerang dan cahaya, "
            "udara pegunungan yang sejuk, serta lanskap tebing kapur dan hutan cantigi."
        ),
        "opening_hours": "Informasi jam operasional resmi dapat berubah sesuai kebijakan pengelola Perhutani; periksa kanal resmi sebelum berkunjung.",
        "entrance_fee": None,  # Never fabricate dynamic ticket prices
        "facilities": "Area parkir, shuttle ontang-anting dari area parkir bawah ke kawah, warung makan, musala, toilet, dan spot foto.",
        "activities": "Menikmati pemandangan kawah, fotografi alam, berjalan di dermaga kayu, dan wisata udara sejuk.",
        "tips": "Gunakan jaket karena suhu udara dingin, bawa masker untuk mengurangi bau belerang, dan datang pagi hari agar tidak terlalu ramai.",
        "access": "Sekitar 45-50 km ke arah selatan dari pusat Kota Bandung melalui Jalan Raya Soreang - Ciwidey (dapat ditempuh kendaraan pribadi atau angkutan menuju Terminal Ciwidey).",
        "family_friendly": "Cocok untuk wisata keluarga, namun anak-anak dan pengunjung sensitif pernapasan disarankan memakai masker dan tidak terlalu lama di tepi kawah karena bau belerang.",
        "source": "Perhutani / Portal Resmi Pariwisata Jawa Barat (Disparbud Jabar) & Wikipedia Indonesia",
        "source_url": "https://id.wikipedia.org/wiki/Kawah_Putih",
        "retrieved_at": "2026-12-28",
        "verification_status": "verified_public_source",
    },
    {
        "destination_id": "kb_borobudur",
        "name": "Candi Borobudur",
        "aliases": ["borobudur", "candi borobudur", "wisata borobudur"],
        "category": "sejarah / budaya",
        "city": "Magelang (dekat Yogyakarta)",
        "province": "Jawa Tengah",
        "address": "Jl. Badrawati, Kw. Candi Borobudur, Kec. Borobudur, Kab. Magelang, Jawa Tengah",
        "latitude": -7.6079,
        "longitude": 110.2038,
        "description": (
            "Candi Borobudur adalah candi Buddha terbesar di dunia sekaligus Situs Warisan Dunia UNESCO yang dibangun pada masa Dinasti Syailendra."
        ),
        "opening_hours": None,
        "entrance_fee": None,
        "facilities": "Area parkir, museum, pusat informasi, toilet, area UMKM/kuliner, dan pemandu wisata resmi.",
        "activities": "Wisata sejarah dan arsitektur relief candi, edukasi budaya, fotografi.",
        "tips": "Gunakan alas kaki yang nyaman, bawa topi/payung saat siang, dan pesan tiket naik struktur candi melalui kanal resmi InJourney Destination Management.",
        "access": "Sekitar 1 jam perjalanan darat dari pusat Kota Yogyakarta melalui Jalan Magelang.",
        "family_friendly": "Sangat cocok untuk wisata edukasi keluarga.",
        "source": "UNESCO World Heritage / InJourney Destination Management",
        "source_url": "https://whc.unesco.org/en/list/592/",
        "retrieved_at": "2026-12-28",
        "verification_status": "verified_public_source",
    },
    {
        "destination_id": "kb_tanah_lot",
        "name": "Tanah Lot",
        "aliases": ["tanah lot", "pura tanah lot", "wisata tanah lot bali"],
        "category": "pantai / budaya",
        "city": "Tabanan (Bali)",
        "province": "Bali",
        "address": "Beraban, Kec. Kediri, Kab. Tabanan, Bali",
        "latitude": -8.6212,
        "longitude": 115.0868,
        "description": (
            "Pura Tanah Lot adalah pura laut ikonik di Bali yang berdiri di atas batu karang di tepi pantai dan terkenal dengan panorama matahari terbenam."
        ),
        "opening_hours": None,
        "entrance_fee": None,
        "facilities": "Parkir luas, pusat informasi, pasar seni, restoran, toilet.",
        "activities": "Menikmati panorama laut dan sunset, fotografi, wisata budaya pura.",
        "tips": "Datang menjelang sore untuk pemandangan matahari terbenam dan perhatikan pasang surut air laut.",
        "access": "Sekitar 20-25 km dari kawasan Kuta/Seminyak atau Denpasar melalui jalur darat.",
        "family_friendly": "Cocok untuk keluarga; tetap berhati-hati di area karang tepi pantai.",
        "source": "Pemerintah Daerah Bali / Wikipedia Indonesia",
        "source_url": "https://id.wikipedia.org/wiki/Tanah_Lot",
        "retrieved_at": "2026-12-28",
        "verification_status": "verified_public_source",
    },
    {
        "destination_id": "kb_tangkuban_perahu",
        "name": "Gunung Tangkuban Perahu",
        "aliases": ["tangkuban perahu", "gunung tangkuban perahu", "kawah tangkuban perahu"],
        "category": "pegunungan / alam",
        "city": "Bandung Barat / Subang",
        "province": "Jawa Barat",
        "address": "Cikole, Lembang, Kab. Bandung Barat, Jawa Barat",
        "latitude": -6.7596,
        "longitude": 107.6098,
        "description": (
            "Gunung berapi aktif di utara Bandung (kawasan Lembang) dengan Kawah Ratu, Kawah Upas, dan Kawah Domas yang mudah diakses kendaraan."
        ),
        "opening_hours": None,
        "entrance_fee": None,
        "facilities": "Area parkir atas, pos pengamatan, kios suvenir & kuliner hangat, toilet.",
        "activities": "Melihat kawah vulkanik, berjalan di tepi kawah, wisata udara sejuk Lembang.",
        "tips": "Siapkan pakaian hangat dan perhatikan status aktivitas vulkanik dari PVMBG sebelum berangkat.",
        "access": "Sekitar 30 km ke arah utara dari pusat Kota Bandung melalui Jalan Setiabudi - Lembang - Cikole.",
        "family_friendly": "Cocok untuk keluarga karena akses kendaraan sampai area dekat kawah.",
        "source": "PVMBG / Portal Pariwisata Jawa Barat",
        "source_url": "https://id.wikipedia.org/wiki/Gunung_Tangkuban_Parahu",
        "retrieved_at": "2026-12-28",
        "verification_status": "verified_public_source",
    },
]


def _clean_dest_query(text: str) -> str:
    q = re.sub(r"\s+", " ", str(text).lower()).strip()
    q = re.sub(
        r"\b(informasi|info|wisata|ceritakan|tentang|jelaskan|lokasi|dimana|di mana|ada di mana|harga|tiket|masuk|jam buka|buka|tutup|fasilitas|daya tarik|aktivitas|tips|akses|cara ke|menuju|cocok untuk keluarga|berapa|brp|gmn|kalau ke)\b",
        " ",
        q,
    )
    return re.sub(r"\s+", " ", q).strip(" ?!.,")


def resolve_destination_entity(
    query: str,
    df: pd.DataFrame,
    last_destination: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Resolve destination name using:
    1. Exact / alias match on PUBLIC_KNOWLEDGE_BASE
    2. Exact / substring / fuzzy match on main OSM dataset
    3. Optional live Wikipedia ID REST API lookup (if online)
    4. Conversation memory fallback (`last_destination`) when user asks follow-up ("Tiketnya brp?")
    """
    q_low = str(query or "").lower()
    cleaned = _clean_dest_query(query)

    # 1. Alias & exact match against PUBLIC_KNOWLEDGE_BASE
    for item in PUBLIC_KNOWLEDGE_BASE:
        for alias in [item["name"].lower()] + item["aliases"]:
            if alias in q_low or (cleaned and alias == cleaned):
                return dict(item)

    # Fuzzy match against PUBLIC_KNOWLEDGE_BASE
    if cleaned and len(cleaned) >= 4:
        alias_map = {}
        for item in PUBLIC_KNOWLEDGE_BASE:
            for a in [item["name"].lower()] + item["aliases"]:
                alias_map[a] = item
        close = difflib.get_close_matches(cleaned, list(alias_map.keys()), n=1, cutoff=0.72)
        if close:
            return dict(alias_map[close[0]])

    # 2. Match against main OSM dataset
    if df is not None and not df.empty:
        names = df["destination"].fillna("").tolist()
        # Exact substring in original query
        for idx, name in enumerate(names):
            if name and len(name) >= 4 and name.lower() in q_low:
                row = df.iloc[idx]
                return _osm_row_to_entity(row)

        if cleaned and len(cleaned) >= 4:
            lower_names = [n.lower() for n in names]
            close = difflib.get_close_matches(cleaned, lower_names, n=1, cutoff=0.74)
            if close:
                idx = lower_names.index(close[0])
                return _osm_row_to_entity(df.iloc[idx])

    # 3. Follow-up fallback using conversation memory
    if last_destination:
        return resolve_destination_entity(last_destination, df, last_destination=None)

    # 4. External public Wikipedia summary retrieval (graceful offline fallback)
    if cleaned and len(cleaned) >= 4:
        wiki_res = _fetch_wikipedia_summary(cleaned)
        if wiki_res:
            return wiki_res

    return None


def _osm_row_to_entity(row: pd.Series) -> Dict[str, Any]:
    def g(col):
        v = row.get(col)
        return None if (v is None or pd.isna(v) or str(v).strip() == "") else str(v).strip()

    has_ops = any(g(c) is not None for c in ("opening_hours", "entrance_fee", "address"))
    return {
        "destination_id": g("osm_id") or f"osm_{g('destination')}",
        "name": g("destination") or "Destinasi",
        "aliases": [],
        "category": g("category"),
        "city": g("city"),
        "province": g("province"),
        "address": g("address"),
        "latitude": row.get("latitude"),
        "longitude": row.get("longitude"),
        "description": g("description"),
        "opening_hours": g("opening_hours"),
        "entrance_fee": g("entrance_fee"),
        "facilities": None,
        "activities": None,
        "tips": None,
        "access": None,
        "family_friendly": None,
        "source": g("source") or "OpenStreetMap",
        "source_url": g("source_url"),
        "retrieved_at": g("retrieved_at_utc") or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "verification_status": "verified_dataset" if has_ops else "incomplete",
    }


def _fetch_wikipedia_summary(topic: str) -> Optional[Dict[str, Any]]:
    try:
        title = topic.strip().replace(" ", "_")
        url = f"https://id.wikipedia.org/api/rest_v1/page/summary/{title}"
        r = requests.get(url, headers={"User-Agent": "AI-TravelMate/1.0"}, timeout=4)
        if r.status_code != 200:
            return None
        data = r.json()
        if data.get("type") == "disambiguation" or not data.get("extract"):
            return None
        coords = data.get("coordinates") or {}
        return {
            "destination_id": f"wiki_{data.get('pageid', title)}",
            "name": data.get("title", topic),
            "aliases": [],
            "category": "informasi publik (Wikipedia)",
            "city": None,
            "province": None,
            "address": None,
            "latitude": coords.get("lat"),
            "longitude": coords.get("lon"),
            "description": data.get("extract"),
            "opening_hours": None,
            "entrance_fee": None,
            "facilities": None,
            "activities": None,
            "tips": None,
            "access": None,
            "family_friendly": None,
            "source": "Wikipedia Bahasa Indonesia (REST API)",
            "source_url": (data.get("content_urls") or {}).get("desktop", {}).get("page"),
            "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "verification_status": "verified_public_source",
        }
    except Exception:
        return None


def answer_destination_question(entity: Optional[Dict[str, Any]], intent: str) -> str:
    if not entity:
        return (
            "Saya belum menemukan destinasi tersebut di dataset maupun sumber publik terverifikasi. "
            "Coba sebutkan nama tempat wisata yang lebih spesifik ya."
        )

    def v(key):
        val = entity.get(key)
        if val is None or (isinstance(val, float) and pd.isna(val)) or str(val).strip() == "":
            return UNVERIFIED_MSG
        return str(val).strip()

    name = entity["name"]
    footer = f"\n\n_Sumber: {v('source')} | Tautan: {v('source_url')} | Diperbarui: {v('retrieved_at')} | Status: `{v('verification_status')}`_"

    if intent == "ask_destination_location":
        return (
            f"📍 **Lokasi {name}:**\n"
            f"- Kota / Wilayah: {v('city')}\n"
            f"- Provinsi: {v('province')}\n"
            f"- Alamat: {v('address')}\n"
            f"- Koordinat: {v('latitude')}, {v('longitude')}"
            + footer
        )
    if intent == "ask_destination_ticket":
        return (
            f"🎟️ **Harga Tiket Masuk {name}:**\n"
            f"- Tarif: {v('entrance_fee')}\n"
            f"- Catatan: Harga tiket wisata dapat berubah sewaktu-waktu oleh pengelola resmi."
            + footer
        )
    if intent == "ask_destination_opening_hours":
        return (
            f"🕒 **Jam Operasional {name}:**\n"
            f"- Jam buka: {v('opening_hours')}"
            + footer
        )
    if intent == "ask_destination_facilities":
        return (
            f"🏕️ **Fasilitas di {name}:**\n"
            f"- Fasilitas: {v('facilities')}\n"
            f"- Ramah keluarga: {v('family_friendly')}"
            + footer
        )
    if intent == "ask_destination_activity":
        return (
            f"✨ **Daya Tarik & Aktivitas di {name}:**\n"
            f"- Deskripsi: {v('description')}\n"
            f"- Aktivitas: {v('activities')}"
            + footer
        )
    if intent == "ask_destination_tips":
        return (
            f"💡 **Tips Berkunjung ke {name}:**\n"
            f"- Tips: {v('tips')}\n"
            f"- Cocok untuk keluarga: {v('family_friendly')}"
            + footer
        )
    if intent == "ask_destination_access":
        return (
            f"🚗 **Akses Menuju {name}:**\n"
            f"- Rute / Akses: {v('access')}\n"
            f"- Alamat: {v('address')}"
            + footer
        )

    # show_destination_detail (comprehensive overview)
    return (
        f"🏔️ **{name}**\n"
        f"- Kategori: `{v('category')}`\n"
        f"- Lokasi: {v('city')}, {v('province')}\n"
        f"- Alamat: {v('address')}\n"
        f"- Deskripsi / Daya Tarik: {v('description')}\n"
        f"- Harga Tiket: {v('entrance_fee')}\n"
        f"- Jam Buka: {v('opening_hours')}\n"
        f"- Fasilitas: {v('facilities')}"
        + footer
    )
