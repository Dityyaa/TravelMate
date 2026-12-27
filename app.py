import os
import re
import math
import difflib
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="AI TravelMate — Asisten Wisata Indonesia",
    page_icon="🧭",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CLEAN_PATH = os.path.join(BASE_DIR, "output", "datasets", "travel_destinations_clean.csv")
TFIDF_MODEL_PATH = os.path.join(BASE_DIR, "output", "models", "travelmate_intent_model.joblib")
INDOBERT_MODEL_DIR = os.path.join(BASE_DIR, "output", "models", "indobert_intent_model")
PLOT_CATEGORIES_PATH = os.path.join(BASE_DIR, "output", "plots", "top_15_categories.png")
PLOT_CM_TFIDF_PATH = os.path.join(BASE_DIR, "output", "plots", "confusion_matrix_intent.png")
PLOT_CM_INDOBERT_PATH = os.path.join(BASE_DIR, "output", "plots", "confusion_matrix_indobert.png")

CATEGORY_SYNONYMS = {
    "alam": ["alam", "nature", "nature_reserve", "waterfall", "peak", "park", "hot_spring", "cave_entrance", "viewpoint", "camp_site", "picnic_site"],
    "pantai": ["pantai", "beach"],
    "sejarah": ["sejarah", "historic", "monument", "memorial", "archaeological_site", "castle", "ruins", "fort", "museum"],
    "museum": ["museum", "gallery"],
    "keluarga": ["keluarga", "theme_park", "zoo", "aquarium", "park", "picnic_site"],
    "kuliner": ["kuliner", "makanan", "restaurant", "cafe"],
    "pegunungan": ["pegunungan", "peak", "viewpoint", "volcano", "gunung"],
}

# Bounding box koordinat kota/wilayah agar destinasi tidak pernah terlewat meski tag addr:city kosong
CITY_BBOXES = {
    "Bandung": (-7.08, 107.45, -6.75, 107.82),
    "Jakarta": (-6.38, 106.68, -6.08, 106.98),
    "Bogor": (-6.75, 106.68, -6.48, 107.02),
    "Yogyakarta": (-8.02, 110.22, -7.62, 110.55),
    "Semarang": (-7.15, 110.25, -6.92, 110.52),
    "Solo": (-7.65, 110.75, -7.50, 110.90),
    "Malang": (-8.15, 112.48, -7.82, 112.78),
    "Surabaya": (-7.36, 112.60, -7.18, 112.85),
    "Banyuwangi": (-8.65, 113.95, -7.95, 114.48),
    "Bali": (-8.85, 114.42, -8.05, 115.72),
    "Lombok": (-8.98, 115.82, -8.18, 116.78),
    "Labuan Bajo": (-8.78, 119.65, -8.35, 120.10),
    "Medan": (3.40, 98.52, 3.78, 98.82),
    "Danau Toba": (2.30, 98.45, 2.95, 99.15),
    "Padang": (-1.10, 100.28, -0.78, 100.50),
    "Palembang": (-3.08, 104.65, -2.88, 104.88),
    "Batam": (0.95, 103.88, 1.22, 104.18),
    "Makassar": (-5.24, 119.36, -5.04, 119.55),
    "Manado": (1.38, 124.75, 1.62, 124.95),
    "Balikpapan": (-1.32, 116.72, -1.10, 117.02),
    "Pontianak": (-0.12, 109.25, 0.05, 109.42),
    "Raja Ampat": (-1.20, 129.80, 0.25, 131.30),
}

CITY_ALIASES = {
    "jogja": "Yogyakarta",
    "jogjakarta": "Yogyakarta",
    "yogya": "Yogyakarta",
    "surakarta": "Solo",
    "pulau dewata": "Bali",
    "denpasar": "Bali",
    "ubud": "Bali",
    "kuta": "Bali",
    "batu": "Malang",
    "toba": "Danau Toba",
}

ITINERARY_KEYWORDS = ["itinerary", "itinerari", "itinery", "initeri", "jadwal", "rencana", "rundown"]
DECLINE_KEYWORDS = ["nggak", "ngga", "gausah", "enggak", "cukup", "sudah"]
COMPLAINT_KEYWORDS = ["cocok", "ganti", "tukar", "ubah", "lain", "bosen", "bosan", "skip", "komplen", "komplain", "jelek", "suka"]
GREETING_KEYWORDS = ["halo", "hallo", "hai", "hello", "permisi", "pagi", "siang", "sore", "malam"]
THANKS_KEYWORDS = ["terima", "makasih", "mksh", "thanks", "thank"]


@st.cache_data
def load_destinations() -> pd.DataFrame:
    if not os.path.exists(DATA_CLEAN_PATH):
        return pd.DataFrame()
    return pd.read_csv(DATA_CLEAN_PATH)


@st.cache_resource
def load_tfidf_model():
    if os.path.exists(TFIDF_MODEL_PATH):
        return joblib.load(TFIDF_MODEL_PATH)
    return None


@st.cache_resource
def load_indobert_model():
    if not os.path.exists(INDOBERT_MODEL_DIR):
        return None, None
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        tokenizer = AutoTokenizer.from_pretrained(INDOBERT_MODEL_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(INDOBERT_MODEL_DIR)
        model.eval()
        return tokenizer, model
    except Exception:
        return None, None


def normalize_query(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def _tokenize(text: str):
    return re.findall(r"[a-z0-9]+", normalize_query(text))


def _fuzzy_any(tokens, targets, cutoff=0.72) -> bool:
    for tok in tokens:
        if len(tok) < 3:
            continue
        if difflib.get_close_matches(tok, targets, n=1, cutoff=cutoff):
            return True
    return False


def extract_city(text: str):
    q = normalize_query(text)
    # 1. Exact alias & exact city name
    for alias, canonical in CITY_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", q):
            return canonical
    for place in CITY_BBOXES:
        if place.lower() in q:
            return place

    # 2. Fuzzy match (typo tolerance) pada unigram & bigram
    tokens = _tokenize(text)
    candidates = tokens + [f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens) - 1)]
    all_city_lookup = {name.lower(): name for name in CITY_BBOXES}
    all_city_lookup.update(CITY_ALIASES)
    city_keys = list(all_city_lookup.keys())

    best_match = None
    best_score = 0.0
    for cand in candidates:
        if len(cand) < 4:
            continue
        matches = difflib.get_close_matches(cand, city_keys, n=1, cutoff=0.72)
        if matches:
            score = difflib.SequenceMatcher(None, cand, matches[0]).ratio()
            if score > best_score:
                best_score = score
                best_match = all_city_lookup[matches[0]]
    return best_match


def extract_category(text: str):
    q = normalize_query(text)
    # 1. Exact keyword match
    for category, words in CATEGORY_SYNONYMS.items():
        if any(re.search(rf"\b{re.escape(word)}\b", q) or word in q for word in words):
            return category

    # 2. Fuzzy match (typo tolerance, misal 'patai', 'alamm', 'sejarh', 'musem')
    tokens = _tokenize(text)
    word_to_cat = {}
    for category, words in CATEGORY_SYNONYMS.items():
        word_to_cat[category] = category
        for w in words:
            word_to_cat[w] = category
    vocab = list(word_to_cat.keys())

    for tok in tokens:
        if len(tok) < 4:
            continue
        matches = difflib.get_close_matches(tok, vocab, n=1, cutoff=0.74)
        if matches:
            return word_to_cat[matches[0]]
    return None


def search_destinations(df: pd.DataFrame, city=None, category=None, keyword=None, exclude=None, limit=15) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    result = df.copy()

    if exclude:
        excl_set = {str(x).lower() for x in exclude}
        result = result[~result["destination"].fillna("").str.lower().isin(excl_set)]

    if city:
        canonical_city = CITY_ALIASES.get(city.lower(), city)
        text_mask = (
            result["city"].fillna("").str.contains(canonical_city, case=False, regex=False)
            | result["province"].fillna("").str.contains(canonical_city, case=False, regex=False)
            | result["address"].fillna("").str.contains(canonical_city, case=False, regex=False)
            | result["destination"].fillna("").str.contains(canonical_city, case=False, regex=False)
        )
        if canonical_city in CITY_BBOXES and {"latitude", "longitude"}.issubset(result.columns):
            s, w, n, e = CITY_BBOXES[canonical_city]
            geo_mask = result["latitude"].between(s, n) & result["longitude"].between(w, e)
            result = result[text_mask | geo_mask]
        else:
            result = result[text_mask]

    if category:
        cat = category.lower()
        terms = CATEGORY_SYNONYMS.get(cat, [cat])
        cat_series = result["category"].fillna("").str.lower()
        desc_series = result["description"].fillna("").str.lower()
        dest_series = result["destination"].fillna("").str.lower()
        mask = pd.Series(False, index=result.index)
        for term in terms:
            mask = (
                mask
                | cat_series.str.contains(term, regex=False)
                | desc_series.str.contains(term, regex=False)
                | dest_series.str.contains(term, regex=False)
            )
        result = result[mask]

    if keyword:
        kw = keyword.strip()
        kw_mask = (
            result["destination"].fillna("").str.contains(kw, case=False, regex=False)
            | result["description"].fillna("").str.contains(kw, case=False, regex=False)
            | result["address"].fillna("").str.contains(kw, case=False, regex=False)
        )
        exact_res = result[kw_mask]
        if not exact_res.empty:
            result = exact_res
        else:
            # Fallback fuzzy match untuk nama destinasi yang typo (misal 'borobdur')
            kw_low = kw.lower()
            scores = result["destination"].fillna("").str.lower().apply(
                lambda name: difflib.SequenceMatcher(None, kw_low, name).ratio()
            )
            result = result[scores >= 0.65].assign(_sim=scores[scores >= 0.65]).sort_values("_sim", ascending=False)

    columns = [
        "destination", "category", "city", "province", "address",
        "opening_hours", "entrance_fee", "latitude", "longitude", "source_url",
    ]
    available = [c for c in columns if c in result.columns]
    return result[available].head(limit)


def _format_itinerary_df(chosen: pd.DataFrame) -> str:
    lines = []
    for day_label, group in chosen.groupby("hari", sort=False):
        lines.append(f"**{day_label}:**")
        for _, row in group.iterrows():
            cat = row.get("category") or "kategori tidak tersedia"
            lines.append(f"- {row['destination']} (`{cat}`)")
    return "\n".join(lines)


def create_itinerary(df: pd.DataFrame, city=None, days=1, category=None, exclude=None):
    candidates = search_destinations(df, city=city, category=category, exclude=exclude, limit=100)
    if candidates.empty:
        return "Belum ada destinasi lain yang cocok di dataset. Coba kota atau kategori lain.", pd.DataFrame()
    days = max(1, min(int(days), 7))
    per_day = max(1, math.ceil(min(len(candidates), days * 3) / days))
    chosen = candidates.head(days * per_day).copy()
    day_col = []
    for day in range(days):
        group = chosen.iloc[day * per_day : (day + 1) * per_day]
        for _ in range(len(group)):
            day_col.append(f"Hari {day + 1}")
    chosen = chosen.iloc[: len(day_col)].copy()
    chosen.insert(0, "hari", day_col)
    return _format_itinerary_df(chosen), chosen


def replace_itinerary_day(df: pd.DataFrame, prev_df: pd.DataFrame, target_day: int, city=None, category=None, exclude=None):
    day_label = f"Hari {target_day}"
    if prev_df is None or prev_df.empty or "hari" not in prev_df.columns or day_label not in prev_df["hari"].values:
        return None, pd.DataFrame(), []
    old_day_rows = prev_df[prev_df["hari"] == day_label]
    need_count = len(old_day_rows)
    removed_names = old_day_rows["destination"].dropna().tolist()
    all_exclude = set(exclude or []) | set(prev_df["destination"].dropna().tolist())
    fresh = search_destinations(df, city=city, category=category, exclude=all_exclude, limit=need_count)
    if fresh.empty:
        return None, pd.DataFrame(), removed_names
    fresh = fresh.copy()
    fresh.insert(0, "hari", [day_label] * len(fresh))

    # Susun ulang dataframe dengan menjaga urutan hari
    parts = []
    replaced_inserted = False
    for h_val, grp in prev_df.groupby("hari", sort=False):
        if h_val == day_label:
            parts.append(fresh)
            replaced_inserted = True
        else:
            parts.append(grp)
    if not replaced_inserted:
        parts.append(fresh)
    new_df = pd.concat(parts, ignore_index=True)
    return _format_itinerary_df(new_df), new_df, removed_names


def predict_intent(user_text: str, backend: str, tfidf_model, ib_tokenizer, ib_model):
    if backend == "IndoBERT (indobenchmark/indobert-base-p1)" and ib_model is not None:
        import torch

        inputs = ib_tokenizer(user_text, return_tensors="pt", truncation=True, max_length=48)
        with torch.no_grad():
            logits = ib_model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0)
            conf, idx = torch.max(probs, dim=-1)
        label = ib_model.config.id2label[int(idx.item())]
        return label, float(conf.item())

    if tfidf_model is not None:
        intent = tfidf_model.predict([user_text])[0]
        conf = float(tfidf_model.predict_proba([user_text]).max())
        return intent, conf

    return "unknown", 0.0


def run_conversational_agent(user_text: str, df: pd.DataFrame, backend: str, tfidf_model, ib_tokenizer, ib_model, ctx: dict):
    if df.empty:
        return "Dataset destinasi belum tersedia.", pd.DataFrame(), "error", 0.0, ctx

    q = normalize_query(user_text)
    tokens = _tokenize(user_text)
    intent, confidence = predict_intent(user_text, backend, tfidf_model, ib_tokenizer, ib_model)

    mentioned_city = extract_city(user_text)
    mentioned_category = extract_category(user_text)
    days_match = re.search(r"(\d+)\s*hari", q)
    day_target_match = re.search(r"hari\s*(?:ke[-\s]*)?(\d+)", q)

    is_complaint = (
        any(p in q for p in ["tidak cocok", "kurang cocok", "tidak suka", "kurang suka", "ganti destinasi", "cari yang lain", "rekomendasi lain"])
        or _fuzzy_any(tokens, COMPLAINT_KEYWORDS, cutoff=0.75)
    )
    wants_itinerary = (
        (
            intent == "create_itinerary"
            or "rencana perjalanan" in q
            or _fuzzy_any(tokens, ITINERARY_KEYWORDS, cutoff=0.68)
            or (days_match is not None)
        )
        and not is_complaint
    )
    declines = (
        not is_complaint
        and (
            "gak usah" in q
            or "itu aja" in q
            or q.strip() == "tidak"
            or _fuzzy_any(tokens, DECLINE_KEYWORDS, cutoff=0.78)
        )
    )
    is_greeting = intent == "greeting" or _fuzzy_any(tokens, GREETING_KEYWORDS, cutoff=0.78)
    is_thanks = intent == "thanks" or _fuzzy_any(tokens, THANKS_KEYWORDS, cutoff=0.75)

    # Update konteks percakapan agar ngalir antar-giliran
    if mentioned_city and mentioned_city != ctx.get("city"):
        ctx["city"] = mentioned_city
        ctx["excluded"] = []
        ctx["last_shown"] = []
        ctx["last_itinerary_df"] = None
        if not mentioned_category:
            ctx["category"] = None
    elif mentioned_city:
        ctx["city"] = mentioned_city
    if mentioned_category:
        ctx["category"] = mentioned_category
        ctx["excluded"] = []

    active_city = ctx.get("city")
    active_category = ctx.get("category")
    prev_mode = ctx.get("last_mode")
    ctx["last_mode"] = None

    # Tangani komplain / permintaan ganti destinasi atau ganti hari tertentu di itinerary
    if is_complaint:
        excluded = list(ctx.get("excluded") or [])
        last_itin_df = ctx.get("last_itinerary_df")

        # Kasus A: Komplain spesifik ke hari ke-N pada itinerary (mis. "tidak cocok dengan hari ke 2")
        if day_target_match and last_itin_df is not None and not last_itin_df.empty:
            target_day = int(day_target_match.group(1))
            text_out, new_df, removed = replace_itinerary_day(
                df, last_itin_df, target_day, city=active_city, category=active_category, exclude=excluded
            )
            if text_out is not None:
                ctx["excluded"] = list(set(excluded) | set(removed))
                ctx["last_itinerary_df"] = new_df
                ctx["last_mode"] = "itinerary"
                return (
                    f"Siap! Destinasi untuk **Hari {target_day}** di **{active_city}** sudah saya ganti dengan pilihan baru:\n\n{text_out}",
                    new_df,
                    "replace_destination",
                    confidence,
                    ctx,
                )

        # Kasus B: Komplain menyebut nama destinasi tertentu yang pernah ditampilkan
        last_shown = ctx.get("last_shown") or []
        mentioned_dests = [d for d in last_shown if d.lower() in q]
        if mentioned_dests:
            excluded.extend(mentioned_dests)
        else:
            excluded.extend(last_shown)
        ctx["excluded"] = list(set(excluded))

        # Jika sebelumnya sedang melihat itinerary, buatkan itinerary baru tanpa destinasi yang dikomplain
        if prev_mode == "itinerary" or (last_itin_df is not None and not last_itin_df.empty and day_target_match is not None):
            days = ctx.get("last_days") or 2
            text_out, chosen_df = create_itinerary(df, city=active_city, days=days, category=active_category, exclude=ctx["excluded"])
            if chosen_df.empty:
                ctx["excluded"] = []
                return (
                    f"Stok alternatif lain di **{active_city}** sudah habis, coba ganti kategori atau pilih kota lain ya.",
                    pd.DataFrame(),
                    "replace_destination",
                    confidence,
                    ctx,
                )
            ctx["last_itinerary_df"] = chosen_df
            ctx["last_shown"] = chosen_df["destination"].dropna().tolist()
            ctx["last_mode"] = "itinerary"
            return (
                f"Oke, saya ganti dengan alternatif itinerary **{days} hari** di **{active_city}**:\n\n{text_out}",
                chosen_df,
                "replace_destination",
                confidence,
                ctx,
            )

        # Kasus C: Ganti daftar rekomendasi destinasi
        if active_city or active_category:
            results = search_destinations(df, city=active_city, category=active_category, exclude=ctx["excluded"], limit=12)
            if results.empty:
                ctx["excluded"] = []
                return (
                    f"Semua destinasi di **{active_city or active_category}** sudah pernah ditampilkan. Mau coba kategori lain atau pindah kota?",
                    pd.DataFrame(),
                    "replace_destination",
                    confidence,
                    ctx,
                )
            ctx["last_shown"] = results["destination"].dropna().tolist()
            ctx["last_mode"] = "city_category" if active_category else "city_only"
            return (
                f"Siap, ini pilihan destinasi lain di **{active_city or ''}** yang belum ditampilkan ({len(results)} tempat):",
                results,
                "replace_destination",
                confidence,
                ctx,
            )

        return "Destinasi atau kota mana yang ingin diganti? Sebutkan saja ya.", pd.DataFrame(), "replace_destination", confidence, ctx

    if declines and not mentioned_city and not mentioned_category and not wants_itinerary:
        ctx["last_mode"] = "done"
        return "Siap! Kalau nanti butuh rekomendasi kota lain atau mau tanya tempat tertentu, kabari aja ya.", pd.DataFrame(), intent, confidence, ctx

    if is_greeting and not mentioned_city and not mentioned_category and not wants_itinerary:
        ctx["last_mode"] = "greeting"
        return "Halo! 👋 Lagi pengen jalan-jalan ke kota mana nih?", pd.DataFrame(), "greeting", confidence, ctx

    if is_thanks and not mentioned_city and not mentioned_category:
        ctx["last_mode"] = "done"
        return "Sama-sama! Semoga liburannya seru ya.", pd.DataFrame(), "thanks", confidence, ctx

    if intent == "help" and not mentioned_city and not mentioned_category and not wants_itinerary:
        return (
            "Kamu bisa langsung sebutin nama kota tujuanmu, misalnya *'Bandung'*, *'Bali'*, atau *'Yogyakarta'* — nanti kita lanjutin pelan-pelan dari situ.",
            pd.DataFrame(),
            intent,
            confidence,
            ctx,
        )

    # Jika user meminta itinerary (baik langsung maupun lanjutan dari kota sebelumnya)
    if wants_itinerary:
        days = int(days_match.group(1)) if days_match else 2
        if not active_city:
            return (
                f"Boleh! Mau dibuatkan itinerary **{days} hari** untuk kota mana?",
                pd.DataFrame(),
                "create_itinerary",
                confidence,
                ctx,
            )
        text_out, chosen_df = create_itinerary(df, city=active_city, days=days, category=active_category, exclude=ctx.get("excluded"))
        ctx["last_mode"] = "itinerary"
        ctx["last_days"] = days
        ctx["last_itinerary_df"] = chosen_df
        if not chosen_df.empty:
            ctx["last_shown"] = chosen_df["destination"].dropna().tolist()
        header = f"Ini rencana perjalanan **{days} hari** di **{active_city}**"
        if active_category:
            header += f" (kategori **{active_category}**)"
        return header + ":\n\n" + text_out, chosen_df, "create_itinerary", confidence, ctx

    # Jika user menyebut kota atau kategori (atau keduanya)
    if mentioned_city or mentioned_category or intent in ["search_destination", "category_search", "budget_recommendation"]:
        if not active_city and not active_category:
            return "Boleh, mau cari destinasi di kota mana nih?", pd.DataFrame(), intent, confidence, ctx

        results = search_destinations(df, city=active_city, category=active_category, exclude=ctx.get("excluded"), limit=12)
        if results.empty:
            return (
                f"Belum ditemukan destinasi yang cocok untuk {active_city or ''} {active_category or ''}. Coba kota atau kategori lain ya.",
                pd.DataFrame(),
                intent,
                confidence,
                ctx,
            )

        ctx["last_shown"] = results["destination"].dropna().tolist()
        ctx["last_itinerary_df"] = None
        msg = "Ini beberapa rekomendasi tempat wisata"
        if active_city:
            msg += f" di **{active_city}**"
        if active_category:
            msg += f" dengan kategori **{active_category}**"
        msg += f" ({len(results)} tempat ditampilkan):"

        if active_city and not active_category:
            ctx["last_mode"] = "city_only"
            msg += "\n\nMau lanjut pilih **kategori** tertentu atau sekalian saya buatkan **itinerary**? Pilih opsi di bawah atau ketik langsung ya:"
        elif active_city and active_category:
            ctx["last_mode"] = "city_category"
            msg += "\n\nMau sekalian saya susunkan **itinerary** perjalanannya, atau ganti kategori?"
        else:
            ctx["last_mode"] = "category_only"
            msg += "\n\nMau difilter ke kota mana nih?"

        return msg, results, intent, confidence, ctx

    # Info destinasi spesifik atau typo nama tempat
    kw_results = search_destinations(df, keyword=user_text, limit=10)
    if not kw_results.empty:
        return f"Saya menemukan {len(kw_results)} tempat yang cocok dengan pencarianmu:", kw_results, intent, confidence, ctx

    return (
        "Boleh ceritakan kota mana yang ingin kamu kunjungi? Misalnya *Bandung*, *Bali*, atau *Yogyakarta*.",
        pd.DataFrame(),
        intent,
        confidence,
        ctx,
    )


def get_followup_suggestions(ctx: dict):
    mode = ctx.get("last_mode")
    city = ctx.get("city")
    if mode == "city_only" and city:
        return [
            ("🌿 Kategori Alam", "alam"),
            ("🏛️ Kategori Sejarah", "sejarah"),
            ("🏖️ Kategori Pantai", "pantai"),
            ("📅 Itinerary 2 Hari", "buatkan itinerary 2 hari"),
            ("🔄 Ganti Rekomendasi", "ganti destinasi lain"),
        ]
    if mode == "city_category" and city:
        return [
            ("📅 Itinerary 1 Hari", "buatkan itinerary 1 hari"),
            ("📅 Itinerary 2 Hari", "buatkan itinerary 2 hari"),
            ("📅 Itinerary 3 Hari", "buatkan itinerary 3 hari"),
            ("🔄 Ganti Rekomendasi", "ganti destinasi lain"),
        ]
    if mode == "itinerary" and city:
        return [
            ("🔄 Ganti Hari ke-2", "tidak cocok dengan hari ke 2"),
            ("🔄 Ganti Semua Destinasi", "ganti destinasi lain"),
            ("📅 Ubah jadi 3 Hari", "buatkan itinerary 3 hari"),
            ("📍 Cari Kota Lain (Bali)", "Bali"),
        ]
    return []


# --- Load Resources ---
destinations_df = load_destinations()
tfidf_model = load_tfidf_model()
ib_tokenizer, ib_model = load_indobert_model()

available_backends = []
if ib_model is not None:
    available_backends.append("IndoBERT (indobenchmark/indobert-base-p1)")
if tfidf_model is not None:
    available_backends.append("TF-IDF + Logistic Regression")

# --- Sidebar ---
st.sidebar.title("🧭 AI TravelMate")
st.sidebar.caption("Asisten Perjalanan Berbasis NLP & OpenStreetMap")

if available_backends:
    selected_backend = st.sidebar.selectbox("Model Klasifikasi Intent", available_backends)
else:
    selected_backend = "Unavailable"
    st.sidebar.error("Model intent belum ditemukan di output/models/.")

if st.sidebar.button("🔄 Reset Percakapan"):
    st.session_state.pop("messages", None)
    st.session_state.pop("chat_ctx", None)
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.metric("Total Destinasi", f"{len(destinations_df):,}" if not destinations_df.empty else "0")
if not destinations_df.empty:
    st.sidebar.metric("Kota / Wilayah", destinations_df["city"].nunique())
    st.sidebar.metric("Kategori Unik", destinations_df["category"].nunique())
st.sidebar.markdown(
    "**Sumber Data:** OpenStreetMap (Overpass API) © OpenStreetMap contributors (ODbL)."
)

# --- Main Header ---
st.title("🧭 AI TravelMate — Asisten Wisata Indonesia")
st.markdown(
    "Asisten perjalanan berbasis **NLP (`indobenchmark/indobert-base-p1` & TF-IDF)** untuk mencari destinasi wisata "
    "dan menyusun *itinerary* dari data OpenStreetMap Indonesia."
)

tab_chat, tab_explore, tab_itinerary, tab_eval = st.tabs([
    "💬 Chat Assistant",
    "🗺️ Jelajahi Destinasi",
    "📅 Perencana Itinerary",
    "📊 Model & Evaluasi",
])

# --- TAB 1: Chat Assistant ---
with tab_chat:
    if "chat_ctx" not in st.session_state:
        st.session_state.chat_ctx = {
            "city": None,
            "category": None,
            "days": None,
            "last_mode": None,
            "last_days": 2,
            "excluded": [],
            "last_shown": [],
            "last_itinerary_df": None,
        }

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Halo! 👋 Lagi pengen jalan-jalan ke kota mana nih?",
                "df": None,
                "meta": None,
            }
        ]

    sample_cols = st.columns(4)
    sample_prompts = ["Bandung", "Bali", "Yogyakarta", "Jakarta"]
    clicked_prompt = None
    for col, prompt_text in zip(sample_cols, sample_prompts):
        if col.button(f"📍 {prompt_text}", key=f"quick_city_{prompt_text}", use_container_width=True):
            clicked_prompt = prompt_text

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])
            if msg.get("df") is not None and not msg["df"].empty:
                st.dataframe(msg["df"], use_container_width=True, hide_index=True)
                if {"latitude", "longitude"}.issubset(msg["df"].columns):
                    map_df = msg["df"][["latitude", "longitude"]].dropna()
                    if not map_df.empty:
                        st.map(map_df)

    # Tombol lanjutan dinamis sesuai konteks percakapan terakhir
    suggestions = get_followup_suggestions(st.session_state.chat_ctx)
    if suggestions:
        sug_cols = st.columns(len(suggestions))
        for idx, (label, payload) in enumerate(suggestions):
            if sug_cols[idx].button(label, key=f"sug_{idx}_{len(st.session_state.messages)}", use_container_width=True):
                clicked_prompt = payload

    user_prompt = st.chat_input("Tulis tujuanmu atau ngobrol santai aja...") or clicked_prompt
    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt, "df": None, "meta": None})
        reply_text, reply_df, intent, conf, new_ctx = run_conversational_agent(
            user_prompt,
            destinations_df,
            selected_backend,
            tfidf_model,
            ib_tokenizer,
            ib_model,
            st.session_state.chat_ctx,
        )
        st.session_state.chat_ctx = new_ctx
        meta_info = f"Model: `{selected_backend}` | Intent: `{intent}` | Confidence: `{conf:.2f}`"
        st.session_state.messages.append({
            "role": "assistant",
            "content": reply_text,
            "df": reply_df,
            "meta": meta_info,
        })
        st.rerun()

# --- TAB 2: Explore Destinations ---
with tab_explore:
    if destinations_df.empty:
        st.warning("Dataset destinasi belum tersedia.")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            city_filter = st.text_input("Filter Kota / Provinsi / Alamat", placeholder="Contoh: Bandung, Bali, Yogyakarta, Jakarta")
        with c2:
            cat_options = ["Semua"] + list(CATEGORY_SYNONYMS.keys()) + sorted(destinations_df["category"].dropna().unique().tolist())
            cat_filter = st.selectbox("Filter Kategori", cat_options)
        with c3:
            kw_filter = st.text_input("Kata Kunci Nama / Deskripsi", placeholder="Contoh: pantai, candi, gunung, taman")

        limit_rows = st.slider("Maksimal hasil ditampilkan", 5, 100, 25)
        filtered = search_destinations(
            destinations_df,
            city=city_filter.strip() or None,
            category=None if cat_filter == "Semua" else cat_filter,
            keyword=kw_filter.strip() or None,
            limit=limit_rows,
        )
        st.write(f"Menampilkan **{len(filtered)}** destinasi:")
        st.dataframe(filtered, use_container_width=True, hide_index=True)

        if not filtered.empty and {"latitude", "longitude"}.issubset(filtered.columns):
            map_data = filtered[["latitude", "longitude"]].dropna()
            if not map_data.empty:
                st.map(map_data)

        csv_bytes = filtered.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            "⬇️ Unduh Hasil Filter (CSV)",
            data=csv_bytes,
            file_name="travelmate_filtered_destinations.csv",
            mime="text/csv",
        )

# --- TAB 3: Itinerary Planner ---
with tab_itinerary:
    st.subheader("Susun Rencana Perjalanan Sederhana")
    ic1, ic2, ic3 = st.columns(3)
    with ic1:
        itin_city = st.text_input("Kota / Wilayah Tujuan", value="Bandung")
    with ic2:
        itin_cat = st.selectbox("Kategori Wisata (Opsional)", ["Semua"] + list(CATEGORY_SYNONYMS.keys()))
    with ic3:
        itin_days = st.number_input("Jumlah Hari", min_value=1, max_value=7, value=2)

    if st.button("Buat Itinerary", type="primary"):
        itin_text, itin_df = create_itinerary(
            destinations_df,
            city=itin_city.strip() or None,
            days=itin_days,
            category=None if itin_cat == "Semua" else itin_cat,
        )
        st.markdown(itin_text)
        if not itin_df.empty:
            st.dataframe(itin_df, use_container_width=True, hide_index=True)
            map_df = itin_df[["latitude", "longitude"]].dropna()
            if not map_df.empty:
                st.map(map_df)

# --- TAB 4: Model & Evaluation ---
with tab_eval:
    st.subheader("Performa Model Klasifikasi Intent")
    m1, m2, m3 = st.columns(3)
    m1.metric("TF-IDF + Logistic Regression", "99.31%", "145 data uji")
    m2.metric("IndoBERT (indobert-base-p1)", "99.31%", "F1: 0.9897 (10 epoch)")
    m3.metric("Dataset Destinasi Bersih", f"{len(destinations_df):,}", "OpenStreetMap")

    p1, p2 = st.columns(2)
    with p1:
        if os.path.exists(PLOT_CM_INDOBERT_PATH):
            st.image(PLOT_CM_INDOBERT_PATH, caption="Confusion Matrix — IndoBERT (indobenchmark/indobert-base-p1)")
        if os.path.exists(PLOT_CATEGORIES_PATH):
            st.image(PLOT_CATEGORIES_PATH, caption="15 Kategori Destinasi Terbanyak (OpenStreetMap)")
    with p2:
        if os.path.exists(PLOT_CM_TFIDF_PATH):
            st.image(PLOT_CM_TFIDF_PATH, caption="Confusion Matrix — TF-IDF + Logistic Regression")
