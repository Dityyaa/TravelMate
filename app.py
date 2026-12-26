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
INTENTS_PATH = os.path.join(BASE_DIR, "output", "datasets", "travel_intents.csv")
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

KNOWN_PLACES = [
    "Jakarta", "Bandung", "Yogyakarta", "Surabaya", "Bali", "Lombok",
    "Medan", "Padang", "Palembang", "Semarang", "Malang", "Makassar",
    "Balikpapan", "Pontianak", "Manado", "Banyuwangi", "Labuan Bajo",
    "Solo", "Surakarta", "Batu", "Ubud", "Kuta", "Jimbaran", "Canggu",
]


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
    for place in KNOWN_PLACES:
        if place.lower() in q:
            return place
    return None


def extract_category(text: str):
    q = normalize_query(text)
    for category, words in CATEGORY_SYNONYMS.items():
        if any(word in q for word in words):
            return category
    return None


def search_destinations(df: pd.DataFrame, city=None, category=None, keyword=None, limit=15) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    result = df.copy()

    if city:
        city_mask = result["city"].fillna("").str.contains(city, case=False, regex=False)
        province_mask = result["province"].fillna("").str.contains(city, case=False, regex=False)
        address_mask = result["address"].fillna("").str.contains(city, case=False, regex=False)
        combined = result[city_mask | province_mask | address_mask]
        if combined.empty:
            dest_mask = result["destination"].fillna("").str.contains(city, case=False, regex=False)
            combined = result[dest_mask]
        result = combined

    if category:
        cat = category.lower()
        terms = CATEGORY_SYNONYMS.get(cat, [cat])
        cat_series = result["category"].fillna("").str.lower()
        desc_series = result["description"].fillna("").str.lower()
        mask = pd.Series(False, index=result.index)
        for term in terms:
            mask = mask | cat_series.str.contains(term, regex=False) | desc_series.str.contains(term, regex=False)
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


def run_agent(user_text: str, df: pd.DataFrame, backend: str, tfidf_model, ib_tokenizer, ib_model):
    if df.empty:
        return "Dataset destinasi belum tersedia.", pd.DataFrame(), "error", 0.0

    intent, confidence = predict_intent(user_text, backend, tfidf_model, ib_tokenizer, ib_model)
    city = extract_city(user_text)
    category = extract_category(user_text)

    if confidence < 0.25:
        return (
            f"Saya belum yakin memahami permintaan itu (confidence {confidence:.2f}). "
            "Coba sebutkan kota atau jenis wisata, misalnya: *'wisata pantai di Bali'* atau *'itinerary 2 hari di Yogyakarta'*.",
            pd.DataFrame(),
            intent,
            confidence,
        )

    if intent == "greeting":
        return (
            "Halo! Saya **AI TravelMate**. Saya bisa membantu mencari destinasi wisata di Indonesia, "
            "memfilter kategori (pantai, alam, museum, sejarah, keluarga), dan menyusun itinerary perjalanan.",
            pd.DataFrame(),
            intent,
            confidence,
        )
    if intent == "thanks":
        return "Sama-sama! Semoga perjalananmu menyenangkan.", pd.DataFrame(), intent, confidence
    if intent == "help":
        return (
            "Kamu bisa mencoba pertanyaan seperti:\n"
            "- *Rekomendasi wisata pantai di Bali*\n"
            "- *Buatkan itinerary 2 hari di Yogyakarta*\n"
            "- *Carikan wisata museum di Yogyakarta*",
            pd.DataFrame(),
            intent,
            confidence,
        )
    if intent == "create_itinerary":
        match = re.search(r"(\d+)\s*hari", normalize_query(user_text))
        days = int(match.group(1)) if match else 2
        text_out, chosen_df = create_itinerary(df, city=city, days=days, category=category)
        return text_out, chosen_df, intent, confidence

    if intent in ["search_destination", "category_search", "budget_recommendation"]:
        results = search_destinations(df, city=city, category=category, limit=12)
        if results.empty:
            return (
                "Belum ditemukan destinasi yang cocok di dataset untuk kombinasi lokasi/kategori tersebut. "
                "Coba kata kunci lain seperti **Bali**, **Yogyakarta**, atau **Lombok**.",
                pd.DataFrame(),
                intent,
                confidence,
            )
        summary = f"Ditemukan **{len(results)}** destinasi yang cocok"
        if city:
            summary += f" di sekitar **{city}**"
        if category:
            summary += f" (kategori **{category}**)"
        return summary + ":", results, intent, confidence

    if intent == "destination_info":
        q = normalize_query(user_text)
        mask = df["destination"].fillna("").str.lower().apply(lambda name: bool(name) and name in q)
        results = df[mask].head(5)
        if results.empty:
            return (
                "Nama destinasi belum ditemukan di dataset. Coba gunakan nama tempat yang lebih spesifik.",
                pd.DataFrame(),
                intent,
                confidence,
            )
        return f"Informasi destinasi yang ditemukan ({len(results)} hasil):", results, intent, confidence

    return "Coba tanyakan destinasi wisata, kategori wisata, atau pembuatan itinerary.", pd.DataFrame(), intent, confidence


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

st.sidebar.markdown("---")
st.sidebar.metric("Total Destinasi", f"{len(destinations_df):,}" if not destinations_df.empty else "0")
if not destinations_df.empty:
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
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Halo! Saya **AI TravelMate**. Mau cari wisata di mana atau buat itinerary berapa hari?",
                "df": None,
                "meta": None,
            }
        ]

    sample_cols = st.columns(4)
    sample_prompts = [
        "Rekomendasi wisata pantai di Bali",
        "Buatkan itinerary 2 hari di Yogyakarta",
        "Wisata museum di Yogyakarta",
        "Apa yang bisa kamu lakukan?",
    ]
    clicked_prompt = None
    for col, prompt_text in zip(sample_cols, sample_prompts):
        if col.button(prompt_text, use_container_width=True):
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

    user_prompt = st.chat_input("Tanyakan destinasi, kategori wisata, atau itinerary...") or clicked_prompt
    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt, "df": None, "meta": None})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        reply_text, reply_df, intent, conf = run_agent(
            user_prompt, destinations_df, selected_backend, tfidf_model, ib_tokenizer, ib_model
        )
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
            city_filter = st.text_input("Filter Kota / Provinsi / Alamat", placeholder="Contoh: Bali, Yogyakarta, Lombok")
        with c2:
            cat_options = ["Semua"] + list(CATEGORY_SYNONYMS.keys()) + sorted(destinations_df["category"].dropna().unique().tolist())
            cat_filter = st.selectbox("Filter Kategori", cat_options)
        with c3:
            kw_filter = st.text_input("Kata Kunci Nama / Deskripsi", placeholder="Contoh: pantai, candi, gunung")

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
        itin_city = st.text_input("Kota / Wilayah Tujuan", value="Yogyakarta")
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
