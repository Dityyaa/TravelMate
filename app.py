import os
import json
import streamlit as st

from travelmate.config import (
    ALL_CATEGORIES,
    OUTPUT_DIR,
    PLOTS_DIR,
)
from travelmate.recommender import load_destinations_df, search_destinations
from travelmate.intent import IntentClassifier
from travelmate.itinerary_manager import create_itinerary, itinerary_to_dataframe, format_itinerary, optimize_itinerary_route
from travelmate.agent import TravelMateAgent, create_initial_state
from travelmate.slot_filling import extract_slots

st.set_page_config(
    page_title="AI TravelMate — Conversational Travel Agent",
    page_icon="🧭",
    layout="wide",
)


@st.cache_data
def get_destinations():
    return load_destinations_df()


@st.cache_resource
def get_classifier():
    return IntentClassifier()


def get_followup_suggestions(state: dict):
    mode = state.get("last_mode")
    loc = state.get("location")
    if mode == "city_only" and loc:
        return [
            ("🌿 Alam & Kuliner", "wisata alam dan kuliner"),
            ("🏛️ Sejarah & Budaya", "wisata sejarah dan budaya"),
            ("🏖️ Pantai", "pantai"),
            ("📅 Itinerary 2 Hari", "buatkan itinerary 2 hari"),
            ("🔄 Ganti Rekomendasi", "ganti destinasi lain"),
        ]
    if mode == "city_category" and loc:
        return [
            ("📅 Itinerary 1 Hari", "buatkan itinerary 1 hari"),
            ("📅 Itinerary 2 Hari", "buatkan itinerary 2 hari"),
            ("📅 Itinerary 3 Hari", "buatkan itinerary 3 hari"),
            ("🔄 Ganti Rekomendasi", "ganti destinasi lain"),
        ]
    if mode == "itinerary" and loc:
        return [
            ("➕ Tambah 1 Hari", "tambah 1 hari lagi"),
            ("➖ Kurangi jadi 1 Hari", "kurangi menjadi 1 hari"),
            ("🧭 Optimasi Rute", "urutkan rute terdekat"),
            ("🔄 Ganti Hari ke-2", "saya tidak cocok dengan hari ke 2"),
            ("🔄 Ganti Destinasi Terakhir", "ganti destinasi terakhir dengan wisata sejarah"),
        ]
    return []


destinations_df = get_destinations()
classifier = get_classifier()
agent = TravelMateAgent(destinations_df, classifier)
available_backends = classifier.available_backends()

# --- Sidebar ---
st.sidebar.title("🧭 AI TravelMate")
st.sidebar.caption("Conversational AI Travel Agent (NLP + OpenStreetMap)")

if available_backends:
    selected_backend = st.sidebar.selectbox("Model Klasifikasi Intent", available_backends)
else:
    selected_backend = "Unavailable"
    st.sidebar.error("Model intent belum ditemukan di output/models/.")

if st.sidebar.button("🔄 Reset Percakapan"):
    st.session_state.pop("messages", None)
    st.session_state.pop("agent_state", None)
    st.rerun()

if "agent_state" not in st.session_state:
    st.session_state.agent_state = create_initial_state()

cur_state = st.session_state.agent_state
st.sidebar.markdown("---")
st.sidebar.subheader("🧠 Memori Percakapan")
st.sidebar.write(f"**Kota:** {cur_state.get('location') or '-'}")
st.sidebar.write(f"**Durasi:** {str(cur_state['duration_days']) + ' hari' if cur_state.get('duration_days') else '-'}")
st.sidebar.write(f"**Kategori:** {', '.join(cur_state['categories']) if cur_state.get('categories') else '-'}")
budget_val = cur_state.get("budget")
budget_str = f"Rp{budget_val:,}".replace(",", ".") if budget_val else "-"
st.sidebar.write(f"**Budget:** {budget_str}")
st.sidebar.write(f"**Jumlah Orang:** {cur_state.get('number_of_people') or '-'}")
st.sidebar.write(f"**Destinasi Terakhir:** {cur_state.get('last_destination') or '-'}")
prefs_list = cur_state.get("travel_preferences") or []
st.sidebar.write(f"**Preferensi:** {', '.join(prefs_list) if prefs_list else '-'}")

st.sidebar.markdown("---")
st.sidebar.metric("Total Destinasi", f"{len(destinations_df):,}" if not destinations_df.empty else "0")
if not destinations_df.empty:
    st.sidebar.metric("Kota / Wilayah", destinations_df["city"].nunique())
    st.sidebar.metric("Kategori Unik", destinations_df["category"].nunique())
st.sidebar.caption("Sumber Data: OpenStreetMap (Overpass API) © OpenStreetMap contributors (ODbL).")

# --- Header ---
st.title("🧭 AI TravelMate — Asisten Wisata Indonesia")
st.markdown(
    "Asisten perjalanan berbasis **NLP (`indobenchmark/indobert-lite-base-p2` & TF-IDF)** dengan "
    "**Conversation Memory**, **Slot Filling**, **Mix Category**, dan **Dynamic Itinerary Manager**."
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
                "content": "Halo! 👋 Lagi pengen jalan-jalan ke kota mana nih?",
                "df": None,
                "meta": None,
            }
        ]

    sample_cols = st.columns(4)
    for col, prompt_txt in zip(sample_cols, ["Bandung", "Tempat ngadem di Bandung", "Informasi wisata Kawah Putih", "Wisata viral di Bandung"]):
        if col.button(f"✨ {prompt_txt}", key=f"quick_city_{prompt_txt}", use_container_width=True):
            st.session_state["_pending_prompt"] = prompt_txt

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

    suggestions = get_followup_suggestions(st.session_state.agent_state)
    if suggestions:
        sug_cols = st.columns(len(suggestions))
        for idx, (label, payload) in enumerate(suggestions):
            if sug_cols[idx].button(label, key=f"sug_{idx}_{len(st.session_state.messages)}", use_container_width=True):
                st.session_state["_pending_prompt"] = payload

    if st.session_state.agent_state.get("itinerary"):
        active_itin_txt = format_itinerary(st.session_state.agent_state["itinerary"])
        st.download_button(
            "⬇️ Unduh Itinerary Aktif (.txt)",
            data=active_itin_txt.encode("utf-8"),
            file_name="travelmate_itinerary.txt",
            mime="text/plain",
        )

    typed_prompt = st.chat_input("Tulis tujuanmu, ubah itinerary, atau komplain jika kurang cocok...")
    user_prompt = typed_prompt or st.session_state.pop("_pending_prompt", None)

    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt, "df": None, "meta": None})
        reply_text, reply_df, intent, conf, new_state = agent.handle_message(
            user_prompt,
            st.session_state.agent_state,
            backend=selected_backend,
        )
        st.session_state.agent_state = new_state
        slang_trace = new_state.get("last_slang_trace") or {}
        norm_note = ""
        if slang_trace.get("replacements"):
            norm_note = f" | Normalisasi: `{slang_trace.get('normalized')}`"
        meta_info = f"Model: `{selected_backend}` | Intent: `{intent}` | Confidence: `{conf:.2f}`{norm_note}"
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
            cat_options = ["Semua"] + ALL_CATEGORIES + sorted(destinations_df["category"].dropna().unique().tolist())
            cat_filter = st.selectbox("Filter Kategori", cat_options)
        with c3:
            kw_filter = st.text_input("Kata Kunci Nama / Deskripsi", placeholder="Contoh: pantai, candi, gunung, taman")

        limit_rows = st.slider("Maksimal hasil ditampilkan", 5, 100, 25)
        filtered = search_destinations(
            destinations_df,
            location=city_filter.strip() or None,
            categories=None if cat_filter == "Semua" else [cat_filter],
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
    st.subheader("Susun Rencana Perjalanan Multi-Kategori")
    ic1, ic2, ic3 = st.columns(3)
    with ic1:
        itin_city = st.text_input("Kota / Wilayah Tujuan", value="Bandung")
    with ic2:
        itin_cats = st.multiselect("Kategori Wisata (bisa pilih lebih dari 1)", ALL_CATEGORIES, default=["alam", "sejarah"])
    with ic3:
        itin_days = st.number_input("Jumlah Hari", min_value=1, max_value=7, value=2)

    if st.button("Buat Itinerary", type="primary"):
        itin_dict = create_itinerary(
            destinations_df,
            location=itin_city.strip() or None,
            days=itin_days,
            categories=itin_cats or None,
        )
        if not itin_dict:
            st.warning("Belum ada destinasi yang cocok di dataset. Coba kota atau kategori lain.")
        else:
            itin_dict, _ = optimize_itinerary_route(itin_dict)
            itin_txt = format_itinerary(itin_dict)
            st.markdown(itin_txt)
            itin_df = itinerary_to_dataframe(itin_dict)
            st.dataframe(itin_df, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Unduh Itinerary (.txt)",
                data=itin_txt.encode("utf-8"),
                file_name="travelmate_itinerary_planner.txt",
                mime="text/plain",
            )
            map_df = itin_df[["latitude", "longitude"]].dropna()
            if not map_df.empty:
                st.map(map_df)

# --- TAB 4: Model & Evaluation ---
with tab_eval:
    st.subheader("Performa Model Klasifikasi 25 Intent (Formal & Bahasa Gaul)")
    report_path = os.path.join(OUTPUT_DIR, "model_comparison_report.json")
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            rep = json.load(f)
        tf = rep.get("tfidf_baseline", {})
        ib = rep.get("indobert_lite_base_p2", {})
        m1, m2, m3 = st.columns(3)
        m1.metric("TF-IDF + Logistic Regression", f"{tf.get('accuracy', 0)*100:.2f}%", f"Formal: {tf.get('formal_accuracy', 0)*100:.1f}% | Gaul: {tf.get('informal_slang_accuracy', 0)*100:.1f}%")
        m2.metric("IndoBERT-lite-base-p2", f"{ib.get('accuracy', 0)*100:.2f}%", f"Formal: {ib.get('formal_accuracy', 0)*100:.1f}% | Gaul: {ib.get('informal_slang_accuracy', 0)*100:.1f}%")
        m3.metric("Dataset Destinasi Bersih", f"{len(destinations_df):,}", f"{rep.get('dataset_rows', 0)} data intent ({rep.get('num_intents', 25)} intent)")

    p1, p2 = st.columns(2)
    cm_ib_16 = os.path.join(PLOTS_DIR, "confusion_matrix_indobert_lite.png")
    cm_tf_25 = os.path.join(PLOTS_DIR, "confusion_matrix_tfidf_25.png")
    cat_plot = os.path.join(PLOTS_DIR, "top_15_categories.png")
    with p1:
        if os.path.exists(cm_ib_16):
            st.image(cm_ib_16, caption="Confusion Matrix — indobenchmark/indobert-lite-base-p2 (25 Intent)")
        if os.path.exists(cat_plot):
            st.image(cat_plot, caption="15 Kategori Destinasi Terbanyak (OpenStreetMap)")
    with p2:
        if os.path.exists(cm_tf_25):
            st.image(cm_tf_25, caption="Confusion Matrix — TF-IDF + Logistic Regression (25 Intent)")

    st.markdown("---")
    st.subheader("🔬 Inspektor Pipeline NLP (Slang Normalizer + IndoBERT-Lite Tokenizer + Slot Filling)")
    inspect_text = st.text_input(
        "Uji kalimat formal atau bahasa gaul:",
        value="Bro, rekomen tempat healing yg nggak terlalu rame di Bandung dong",
    )
    if inspect_text.strip():
        insp_slots = extract_slots(inspect_text)
        ml_int, ml_c = classifier.predict_raw(insp_slots["normalized_text"], selected_backend)
        ic1, ic2 = st.columns(2)
        with ic1:
            st.write("**1. Normalisasi Bahasa Gaul & Negasi**")
            st.json({
                "original_text": insp_slots["original_text"],
                "normalized_text": insp_slots["normalized_text"],
                "slang_replacements": insp_slots["slang_replacements"],
                "has_negation": insp_slots["has_negation"],
            })
            if classifier.ib_tokenizer is not None:
                st.write("**2. Tokenisasi IndoBERT-Lite**")
                st.code(str(classifier.ib_tokenizer.tokenize(insp_slots["normalized_text"])))
        with ic2:
            st.write(f"**3. Prediksi Intent ({selected_backend})**")
            st.metric("Intent Terdeteksi", ml_int, f"Confidence: {ml_c:.2%}")
            st.write("**4. Slot Terstruktur**")
            st.json({
                "location": insp_slots["location"],
                "categories": insp_slots["categories"],
                "travel_preferences": insp_slots["travel_preferences"],
                "popularity_preference": insp_slots["popularity_preference"],
                "requested_count": insp_slots["requested_count"],
                "budget": insp_slots["budget"],
            })
