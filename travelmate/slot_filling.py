import re
import difflib
from typing import Dict, List, Optional, Any

from .config import ALL_CATEGORIES, CATEGORY_SYNONYMS, CITY_ALIASES, CITY_BBOXES
from .slang_normalizer import normalize_slang
from .destination_knowledge import PUBLIC_KNOWLEDGE_BASE

ORDINAL_DAY_MAP = {
    "pertama": 1, "kesatu": 1, "satu": 1,
    "kedua": 2, "dua": 2,
    "ketiga": 3, "tiga": 3,
    "keempat": 4, "empat": 4,
    "kelima": 5, "lima": 5,
    "keenam": 6, "enam": 6,
    "ketujuh": 7, "tujuh": 7,
}

WORD_NUM_MAP = {
    "satu": 1, "sehari": 1, "dua": 2, "tiga": 3,
    "empat": 4, "lima": 5, "enam": 6, "tujuh": 7,
}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", normalize_text(text))


def fuzzy_any(tokens: List[str], targets: List[str], cutoff: float = 0.74) -> bool:
    for tok in tokens:
        if len(tok) < 3:
            continue
        if difflib.get_close_matches(tok, targets, n=1, cutoff=cutoff):
            return True
    return False


CITY_STOPWORDS = {
    "ulang", "buat", "sama", "lain", "kota", "hari", "suka", "baru", "lama",
    "malam", "siang", "pagi", "orang", "jalan", "pantai", "alam", "makan",
    "taman", "gunung", "pulau", "danau", "ganti", "ubah", "tambah", "kurang",
}


def extract_location(text: str) -> Optional[str]:
    q = normalize_text(text)
    for alias, canonical in CITY_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", q):
            return canonical
    for place in CITY_BBOXES:
        if place.lower() in q:
            return place

    tokens = tokenize(text)
    candidates = tokens + [f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens) - 1)]
    lookup = {name.lower(): name for name in CITY_BBOXES}
    lookup.update(CITY_ALIASES)
    keys = list(lookup.keys())

    best_match = None
    best_score = 0.0
    for cand in candidates:
        if len(cand) < 4 or cand in CITY_STOPWORDS:
            continue
        matches = difflib.get_close_matches(cand, keys, n=1, cutoff=0.80)
        if matches:
            score = difflib.SequenceMatcher(None, cand, matches[0]).ratio()
            if score > best_score:
                best_score = score
                best_match = lookup[matches[0]]
    return best_match


def extract_categories(text: str) -> List[str]:
    q = normalize_text(text)
    if any(p in q for p in ["semua kategori", "campurkan semua", "campur semua", "all category"]):
        return list(ALL_CATEGORIES)

    found: List[str] = []
    # Check explicit category keywords in order of appearance
    positions = []
    for cat, words in CATEGORY_SYNONYMS.items():
        for w in [cat] + words:
            m = re.search(rf"\b{re.escape(w)}\b", q)
            if m:
                positions.append((m.start(), cat))
                break
    for _, cat in sorted(positions):
        if cat not in found:
            found.append(cat)

    # Fuzzy fallback for typoed category tokens (e.g. 'alamm', 'patai', 'sejarh', 'kulner')
    if not found:
        word_to_cat = {}
        for cat, words in CATEGORY_SYNONYMS.items():
            word_to_cat[cat] = cat
            for w in words:
                word_to_cat[w] = cat
        vocab = list(word_to_cat.keys())
        for tok in tokenize(text):
            if len(tok) < 4:
                continue
            matches = difflib.get_close_matches(tok, vocab, n=1, cutoff=0.75)
            if matches:
                cat = word_to_cat[matches[0]]
                if cat not in found:
                    found.append(cat)
    return found


def extract_budget(text: str) -> Optional[int]:
    q = normalize_text(text)
    # e.g. "Rp500.000", "rp 500000", "500rb", "500 ribu", "1.5 juta", "budget 300000"
    m_juta = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:juta|jt)\b", q)
    if m_juta:
        val = float(m_juta.group(1).replace(",", "."))
        return int(val * 1_000_000)

    m_ribu = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:ribu|rb|k)\b", q)
    if m_ribu:
        val = float(m_ribu.group(1).replace(",", "."))
        return int(val * 1_000)

    m_rp = re.search(r"(?:(?:budget|anggaran)\s+)?(?:rp\.?\s*)?([\d.,]{4,})", q)
    if m_rp:
        digits = re.sub(r"[^\d]", "", m_rp.group(1))
        if digits:
            return int(digits)
    return None


def extract_number_of_people(text: str) -> Optional[int]:
    q = normalize_text(text)
    m = re.search(r"(\d+)\s*(?:orang|org|pax|peserta|dewasa)\b", q)
    if m:
        return max(1, int(m.group(1)))
    if "solo" in q and "solo" not in (extract_location(text) or "").lower():
        return 1
    if "berdua" in q or "pasangan" in q:
        return 2
    return None


def extract_day_number(text: str) -> Optional[int]:
    q = normalize_text(text)
    m = re.search(r"hari\s*(?:ke[-\s]*)?(\d+)\b", q)
    if m:
        return int(m.group(1))
    for word, num in ORDINAL_DAY_MAP.items():
        if re.search(rf"hari\s*(?:ke[-\s]*)?{word}\b", q):
            return num
    return None


def extract_duration_days(text: str, current_duration: Optional[int] = None) -> Dict[str, Optional[int]]:
    q = normalize_text(text)
    result = {"duration_days": None, "delta_days": None}

    # Relative extend/shorten: "tambah 1 hari lagi", "tambah satu hari", "kurangi 1 hari"
    m_rel_add = re.search(r"(?:tambah|perpanjang|ekstra)\s+(\d+|satu|dua|tiga)\s*hari", q)
    if m_rel_add:
        raw_n = m_rel_add.group(1)
        n = int(raw_n) if raw_n.isdigit() else WORD_NUM_MAP.get(raw_n, 1)
        result["delta_days"] = n
        return result

    m_rel_sub = re.search(r"(?:kurangi|kurangin|potong)\s+(\d+|satu|dua|tiga)\s*hari", q)
    if m_rel_sub:
        raw_n = m_rel_sub.group(1)
        n = int(raw_n) if raw_n.isdigit() else WORD_NUM_MAP.get(raw_n, 1)
        result["delta_days"] = -n
        return result

    # Explicit target duration: "ubah menjadi 3 hari", "2 hari", "sehari"
    # Avoid confusing "hari ke 2" (day_number) with "2 hari" (duration_days)
    m_dur = re.search(r"(\d+)\s*hari\b", q)
    if m_dur:
        result["duration_days"] = max(1, min(7, int(m_dur.group(1))))
        return result

    for word, num in WORD_NUM_MAP.items():
        if re.search(rf"\b{word}\s*hari\b", q) or (word == "sehari" and "sehari" in q):
            result["duration_days"] = num
            return result

    return result


def extract_preferences(text: str) -> List[str]:
    q = normalize_text(text)
    prefs = []
    if any(w in q for w in ["hemat", "murah", "gratis", "terjangkau", "murmer"]):
        prefs.append("hemat")
    if any(w in q for w in ["pertahankan", "jangan hapus", "tetap ada", "sudah ada"]):
        prefs.append("keep_existing")
    if any(w in q for w in ["santai", "tidak padat", "healing", "relaksasi"]):
        prefs.append("relaksasi")
    if any(w in q for w in ["adem", "ngadem", "sejuk", "dingin"]):
        prefs.append("sejuk")
    if any(p in q for p in ["tidak terlalu rame", "nggak terlalu rame", "ga terlalu rame", "tidak ramai", "sepi", "tenang"]):
        prefs.append("tidak_ramai")
    if "worth it" in q or "layak dikunjungi" in q:
        prefs.append("worth_it")
    if any(w in q for w in ["foto", "instagramable", "estetik"]):
        prefs.append("spot_foto")
    return list(dict.fromkeys(prefs))


def extract_popularity_preference(text: str) -> Optional[str]:
    q = normalize_text(text)
    if "hidden gem" in q or "tersembunyi" in q:
        return "hidden_gem"
    if "viral" in q or "tiktok" in q:
        return "viral"
    if any(w in q for w in ["hits", "naik daun", "populer", "trending", "ramai dikunjungi"]):
        return "hits"
    if any(p in q for p in ["tidak terlalu rame", "nggak terlalu rame", "tidak ramai", "sepi"]):
        return "sepi"
    return None


def extract_time_period(text: str) -> Optional[str]:
    q = normalize_text(text)
    for period, words in {
        "akhir_pekan": ["weekend", "akhir pekan", "sabtu", "minggu"],
        "pagi": ["pagi"],
        "siang": ["siang"],
        "sore": ["sore"],
        "malam": ["malam"],
    }.items():
        if any(w in q for w in words):
            return period
    return None


def extract_destination_name(text: str, known_destinations: Optional[List[str]] = None) -> Optional[str]:
    q = normalize_text(text)
    for kb in PUBLIC_KNOWLEDGE_BASE:
        for alias in [kb["name"].lower()] + kb["aliases"]:
            if alias in q:
                return kb["name"]
    if known_destinations:
        for name in sorted(known_destinations, key=len, reverse=True):
            if name and len(name) >= 4 and name.lower() in q:
                return name
    return None


def extract_destination_targets(text: str, known_destinations: Optional[List[str]] = None) -> Dict[str, Any]:
    q = normalize_text(text)
    res: Dict[str, Any] = {
        "destination_to_add": None,
        "destination_to_remove": None,
        "destination_to_replace": None,
        "add_count": None,
    }

    m_add_count = re.search(r"(?:tambah(?:kan)?|masukkan)\s+(\d+)\s*(?:tempat|destinasi|wisata)", q)
    if m_add_count:
        res["add_count"] = int(m_add_count.group(1))

    if any(w in q for w in ["destinasi terakhir", "tempat terakhir", "yang terakhir"]):
        res["destination_to_replace"] = "__LAST__"

    # Match against known destinations (from current itinerary or dataset)
    if known_destinations:
        for name in sorted(known_destinations, key=len, reverse=True):
            if name and name.lower() in q:
                if any(w in q for w in ["hapus", "buang", "hilangkan", "keluarkan"]):
                    res["destination_to_remove"] = name
                elif any(w in q for w in ["ganti", "tukar", "ubah", "tidak cocok", "kurang cocok"]):
                    res["destination_to_replace"] = name
                elif any(w in q for w in ["tambah", "masukkan"]):
                    res["destination_to_add"] = name
                else:
                    res["destination_to_add"] = res["destination_to_add"] or name
                break

    # Regex fallback for "hapus <Nama>" or "ganti <Nama>" when not in known_destinations
    if not res["destination_to_remove"]:
        m_rem = re.search(r"(?:hapus|buang|hilangkan|keluarkan)\s+([a-z0-9\s]{3,40})", q)
        if m_rem:
            cand = m_rem.group(1).strip()
            if not any(w in cand for w in ["hari", "semua", "itinerary"]):
                res["destination_to_remove"] = cand

    if not res["destination_to_replace"]:
        m_rep = re.search(r"(?:ganti|tukar)\s+([a-z0-9\s]{3,40}?)(?:\s+dengan|\s+ke|\s+jadi|$)", q)
        if m_rep:
            cand = m_rep.group(1).strip()
            if cand not in ("destinasi", "tempat", "semua", "rekomendasi") and "hari" not in cand:
                res["destination_to_replace"] = cand

    return res


def _parse_day_token(tok: str) -> Optional[int]:
    tok = tok.strip().lower()
    if tok.isdigit():
        return int(tok)
    return ORDINAL_DAY_MAP.get(tok)


def _extract_count_in_clause(clause: str) -> Optional[int]:
    cleaned = re.sub(
        r"\bhari\s*(?:ke[-\s]*)?(?:\d+|pertama|kesatu|kedua|ketiga|keempat|kelima|keenam|ketujuh|satu|dua|tiga|empat|lima|enam|tujuh)\b",
        "",
        clause,
    )
    cleaned = re.sub(r"\b(?:setiap|tiap|semua)\s*hari\b", "", cleaned)
    num_pat = r"(\d+|satu|dua|tiga|empat|lima|enam|tujuh)"
    m = re.search(rf"\b{num_pat}\b", cleaned)
    if m:
        raw = m.group(1)
        return int(raw) if raw.isdigit() else WORD_NUM_MAP.get(raw)
    return None


def extract_day_rules(text: str) -> List[Dict[str, Any]]:
    """
    Parse per-day or all-days modification rules such as:
    - "Jadikan hari 1 hanya 1 gunung dan hari ke 2 hanya 1 gunung saja."
    - "Hari pertama 2 gunung dan hari kedua 1 gunung."
    - "Setiap hari cukup 1 destinasi."
    - "Hari 1 khusus gunung"
    - "Hari 1 campuran gunung dan kuliner"
    """
    q = normalize_text(text)

    if re.search(r"\b(?:setiap|tiap|semua)\s+hari\b", q):
        cnt = _extract_count_in_clause(q)
        cats = extract_categories(q)
        if cnt is not None or cats:
            return [{
                "apply_all_days": True,
                "day_number": None,
                "destination_count": cnt,
                "categories": cats,
                "operation": "set_destination_count" if cnt is not None else "set_day_category",
            }]

    day_marker = re.compile(
        r"\b(?:hari\s*(?:ke[-\s]*)?(\d+|pertama|kesatu|kedua|ketiga|keempat|kelima|keenam|ketujuh|satu|dua|tiga|empat|lima|enam|tujuh))\b"
    )
    matches = list(day_marker.finditer(q))
    if not matches:
        return []

    rules: List[Dict[str, Any]] = []
    for idx, m in enumerate(matches):
        day_num = _parse_day_token(m.group(1))
        if day_num is None:
            continue
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(q)
        clause = q[start:end].strip()

        cnt = _extract_count_in_clause(clause)
        cats = extract_categories(clause)
        if cnt is not None or cats:
            rules.append({
                "apply_all_days": False,
                "day_number": day_num,
                "destination_count": cnt,
                "categories": cats,
                "operation": "set_destination_count" if cnt is not None else "set_day_category",
            })
    return rules


def extract_quantity(text: str) -> Dict[str, Any]:
    """
    Extract destination quantity & mode from user text without confusing
    duration ('2 hari'), day number ('hari ke 2'), budget ('500rb'), or people ('4 orang').
    """
    q = normalize_text(text)
    # Strip non-quantity numeric expressions first
    cleaned = re.sub(
        r"\bhari\s*(?:ke[-\s]*)?(?:\d+|pertama|kesatu|kedua|ketiga|keempat|kelima|keenam|ketujuh|satu|dua|tiga|empat|lima|enam|tujuh)\b",
        "",
        q,
    )
    cleaned = re.sub(r"\b(?:\d+|satu|dua|tiga|empat|lima|enam|tujuh)\s*hari\b", "", cleaned)
    cleaned = re.sub(r"\b\d+\s*(?:orang|org|pax|peserta|dewasa)\b", "", cleaned)
    cleaned = re.sub(r"(?:rp\.?\s*[\d.,]+|\d+(?:[.,]\d+)?\s*(?:ribu|rb|k|juta|jt)\b)", "", cleaned)

    num_pat = r"(\d+|satu|dua|tiga|empat|lima|enam|tujuh)"

    def _to_int(tok: str) -> Optional[int]:
        return int(tok) if tok.isdigit() else WORD_NUM_MAP.get(tok)

    # 1. "tambahkan 2 tempat lagi", "tambah satu lagi", "tambah 2 gunung"
    m_add = re.search(rf"\b(?:tambah(?:kan|in)?|masukkan)\s+{num_pat}\b", cleaned)
    if m_add:
        return {"requested_count": _to_int(m_add.group(1)), "quantity_mode": "add", "is_exact_count": False}

    # 2. "maksimal 2 tempat", "paling banyak 3 tempat", "max 3"
    m_max = re.search(rf"\b(?:maksimal|maks|max|paling banyak|hingga|sampai)\s+{num_pat}\b", cleaned)
    if m_max:
        return {"requested_count": _to_int(m_max.group(1)), "quantity_mode": "max", "is_exact_count": False}

    # 3. "minimal 2 gunung", "paling sedikit 2", "min 2"
    m_min = re.search(rf"\b(?:minimal|min|paling sedikit|setidaknya|sedikitnya)\s+{num_pat}\b", cleaned)
    if m_min:
        return {"requested_count": _to_int(m_min.group(1)), "quantity_mode": "min", "is_exact_count": False}

    # 4. Exact count: "hanya 1 gunung", "cukup satu", "1 gunung saja", "rekomendasikan 1 gunung", "menjadi satu saja"
    m_exact = re.search(rf"\b{num_pat}\b", cleaned)
    if m_exact:
        return {"requested_count": _to_int(m_exact.group(1)), "quantity_mode": "exact", "is_exact_count": True}

    return {"requested_count": None, "quantity_mode": None, "is_exact_count": False}


def determine_quantity_scope(text: str, qty_info: Dict[str, Any], categories: List[str], day_rules: List[Dict[str, Any]]) -> Optional[str]:
    if qty_info.get("requested_count") is None:
        return None
    q = normalize_text(text)
    if re.search(r"\b(?:semua|tiap|setiap)\s+kategori\b", q):
        return "all_categories_each"
    if re.search(r"\b(?:semua|seluruh|total)\s+(?:destinasi|tempat|wisata|itinerary)\b", q):
        return "total_itinerary"
    if categories:
        return "category"
    if day_rules:
        return "day_total"
    return "total_items"


def extract_slots(text: str, current_state: Optional[Dict[str, Any]] = None, known_destinations: Optional[List[str]] = None) -> Dict[str, Any]:
    """Extract all structured slots from user message after slang normalization without overwriting unrelated context."""
    slang_info = normalize_slang(text)
    norm_text = slang_info["normalized_text"]

    cur_dur = (current_state or {}).get("duration_days")
    dur_info = extract_duration_days(norm_text, current_duration=cur_dur)
    dest_info = extract_destination_targets(norm_text, known_destinations=known_destinations)
    day_rules = extract_day_rules(norm_text)
    qty_info = extract_quantity(norm_text)
    categories = extract_categories(norm_text)
    qty_scope = determine_quantity_scope(norm_text, qty_info, categories, day_rules)

    prefs = list(dict.fromkeys(extract_preferences(text) + slang_info["preferences_inferred"]))

    return {
        "original_text": slang_info["original_text"],
        "normalized_text": norm_text,
        "slang_replacements": slang_info["slang_replacements"],
        "has_negation": slang_info["has_negation"],
        "location": extract_location(norm_text) or extract_location(text),
        "destination_name": extract_destination_name(text, known_destinations=known_destinations),
        "duration_days": dur_info["duration_days"],
        "delta_days": dur_info["delta_days"],
        "categories": categories,
        "budget": extract_budget(text) or extract_budget(norm_text),
        "number_of_people": extract_number_of_people(norm_text),
        "travel_preferences": prefs,
        "popularity_preference": extract_popularity_preference(text),
        "time_period": extract_time_period(text),
        "destination_to_add": dest_info["destination_to_add"],
        "destination_to_remove": dest_info["destination_to_remove"],
        "destination_to_replace": dest_info["destination_to_replace"],
        "add_count": dest_info["add_count"],
        "day_number": extract_day_number(norm_text),
        "day_rules": day_rules,
        "requested_count": qty_info["requested_count"],
        "quantity_mode": qty_info["quantity_mode"],
        "is_exact_count": qty_info["is_exact_count"],
        "quantity_scope": qty_scope,
    }
