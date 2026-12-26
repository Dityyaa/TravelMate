import os
import re
import math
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

KNOWN_PLACES = list(CITY_BBOXES.keys()) + list(CITY_ALIASES.keys())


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


def extract_city(text: str):
    q = normalize_query(text)
    for alias, canonical in CITY_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", q):
            return canonical
    for place in CITY_BBOXES:
        if place.lower() in q:
            return place
    return None


def extract_category(text: str):
    q = normalize_query(text)
    for category, words in CATEGORY_SYNONYMS.items():
        if any(re.search(rf"\b{re.escape(word)}\b", q) or word in q for word in words):
            return category
    return None


def search_destinations(df: pd.DataFrame, city=None, category=None, keyword=None, limit=15) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    result = df.copy()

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
        result = result[kw_mask]

    columns = [
        "destination", "category", "city", "province", "address",
        "opening_hours", "entrance_fee", "latitude", "longitude", "source_url",
    ]
    available = [c for c in columns if c in result.columns]
    return result[available].head(limit)


def create_itinerary(df: pd.DataFrame, city=None, days=1, category=None):
    candidates = search_destinations(df, city=city, category=category, limit=100)
    if candidates.empty:
        return "Belum ada destinasi yang cocok di dataset. Coba kota atau kategori lain.", pd.DataFrame()
    days = max(1, min(int(days), 7))
    per_day = max(1, math.ceil(min(len(candidates), days * 3) / days))
    chosen = candidates.head(days * per_day).copy()
    lines = []
    day_col = []
    for day in range(days):
        group = chosen.iloc[day * per_day : (day + 1) * per_day]
        if group.empty:
            continue
        lines.append(f"**Hari {day + 1}:**")
        for _, row in group.iterrows():
            cat = row.get("category") or "kategori tidak tersedia"
            lines.append(f"- {row['destination']} (`{cat}`)")
            day_col.append(f"Hari {day + 1}")
    chosen = chosen.iloc[: len(day_col)].copy()
    chosen.insert(0, "hari", day_col)
    return "\n".join(lines), chosen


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
    intent, confidence = predict_intent(user_text, backend, tfidf_model, ib_tokenizer, ib_model)

    mentioned_city = extract_city(user_text)
    mentioned_category = extract_category(user_text)
    days_match = re.search(r"(\d+)\s*hari", q)
    wants_itinerary = (
        intent == "create_itinerary"
        or any(w in q for w in ["itinerary", "jadwal", "rencana perjalanan", "rundown"])
        or (days_match is not None)
    )
    declines = any(w in q for w in ["tidak", "nggak", "gak usah", "enggak", "cukup", "itu aja", "sudah"])

    # Update konteks percakapan agar ngalir antar-giliran
    if mentioned_city:
        ctx["city"] = mentioned_city
        # Reset kategori jika user berpindah ke kota baru tanpa menyebut kategori
        if not mentioned_category:
            ctx["category"] = None
    if mentioned_category:
        ctx["category"] = mentioned_category

    active_city = ctx.get("city")
    active_category = ctx.get("category")

    # Jika user menolak tawaran lanjutan (mis. tidak perlu itinerary/kategori)
    if declines and not mentioned_city and not mentioned_category and not wants_itinerary:
        return "Siap! Kalau nanti butuh rekomendasi kota lain atau mau tanya tempat tertentu, kabari aja ya.", pd.DataFrame(), intent, confidence, ctx

    # Sapaan / terima kasih / bantuan (tanpa kota/kategori)
    if intent == "greeting" and not mentioned_city and not mentioned_category:
        return "Halo! 👋 Lagi pengen jalan-jalan ke kota mana nih?", pd.DataFrame(), intent, confidence, ctx

    if intent == "thanks" and not mentioned_city and not mentioned_category:
        return "Sama-sama! Semoga liburannya seru ya.", pd.DataFrame(), intent, confidence, ctx

    if intent == "help" and not mentioned_city and not mentioned_category:
        return (
            "Kamu bisa langsung sebutin nama kota tujuanmu, misalnya *'Bandung'*, *'Bali'*, atau *'Yogyakarta'* — nanti kita lanjutin pelan-pelan dari situ.",
            pd.DataFrame(),
            intent,
            confidence,
            ctx,
        )

    # Jika user meminta itinerary (baik langsung maupun sebagai lanjutan dari kota sebelumnya)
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
        text_out, chosen_df = create_itinerary(df, city=active_city, days=days, category=active_category)
        header = f"Ini rencana perjalanan **{days} hari** di **{active_city}**"
        if active_category:
            header += f" (kategori **{active_category}**)"
        return header + ":\n\n" + text_out, chosen_df, "create_itinerary", confidence, ctx

    # Jika user menyebut kota atau kategori (atau keduanya)
    if mentioned_city or mentioned_category or intent in ["search_destination", "category_search", "budget_recommendation"]:
        if not active_city and not active_category:
            return "Boleh, mau cari destinasi di kota mana nih?", pd.DataFrame(), intent, confidence, ctx

        results = search_destinations(df, city=active_city, category=active_category, limit=12)
        if results.empty:
            return (
                f"Belum ditemukan destinasi yang cocok untuk {active_city or ''} {active_category or ''}. Coba kota atau kategori lain ya.",
                pd.DataFrame(),
                intent,
                confidence,
                ctx,
            )

        msg = f"Ini beberapa rekomendasi tempat wisata"
        if active_city:
            msg += f" di **{active_city}**"
        if active_category:
            msg += f" dengan kategori **{active_category}**"
        msg += f" ({len(results)} tempat ditampilkan):"

        # Tanyakan secara natural sebagai langkah lanjutan
        if active_city and not active_category:
            msg += "\n\nApakah ingin difilter ke **kategori** tertentu (misalnya *alam, pantai, kuliner, sejarah, keluarga*), atau mau sekalian dibuatkan **itinerary**?"
        elif active_city and active_category:
            msg += "\n\nMau sekalian saya susunkan **itinerary** perjalanannya, atau cari kategori lain?"

        return msg, results, intent, confidence, ctx

    # Info destinasi spesifik
    if intent == "destination_info":
        mask = df["destination"].fillna("").str.lower().apply(lambda name: bool(name) and name in q)
        results = df[mask].head(5)
        if not results.empty:
            return f"Informasi destinasi yang ditemukan ({len(results)} hasil):", results, intent, confidence, ctx

    # Fallback pencarian kata kunci bebas di nama destinasi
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
        st.session_state.chat_ctx = {"city": None, "category": None, "days": None}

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
    sample_prompts = [
        "Bandung",
        "Bali",
        "Yogyakarta",
        "Jakarta",
    ]
    clicked_prompt = None
    for col, prompt_text in zip(sample_cols, sample_prompts):
        if col.button(f"📍 {prompt_text}", use_container_width=True):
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

    user_prompt = st.chat_input("Tulis tujuanmu atau ngobrol santai aja...") or clicked_prompt
    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt, "df": None, "meta": None})
        with st.chat_message("user"):
            st.markdown(user_prompt)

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
        with st.chat_message("assistant"):
            st.markdown(reply_text)
            st.caption(meta_info)
            if not reply_df.empty:
                st.dataframe(reply_df, use_container_width=True, hide_index=True)
                if {"latitude", "longitude"}.issubset(reply_df.columns):
                    map_df = reply_df[["latitude", "longitude"]].dropna()
                    if not map_df.empty:
                        st.map(map_df)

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
