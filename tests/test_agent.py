import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from travelmate.recommender import load_destinations_df, search_destinations, format_destination_detail
from travelmate.intent import IntentClassifier
from travelmate.agent import TravelMateAgent, create_initial_state
from travelmate.slot_filling import extract_slots
from travelmate.slang_normalizer import normalize_slang
from travelmate.destination_knowledge import resolve_destination_entity, UNVERIFIED_MSG
from travelmate.social_recommendation import get_trending_recommendations


def run_tests():
    df = load_destinations_df()
    assert not df.empty, "Dataset travel_destinations_clean.csv tidak boleh kosong!"

    classifier = IntentClassifier()
    backends = classifier.available_backends()
    assert backends, "Minimal satu model intent harus tersedia!"
    backend = backends[0]
    agent = TravelMateAgent(df, classifier)

    def new_chat():
        return create_initial_state()

    def ask(state, text):
        reply, out_df, intent, conf, new_state = agent.handle_message(text, state, backend=backend)
        return reply, out_df, intent, conf, new_state

    # 1. Greeting
    st = new_chat()
    reply, _, intent, _, st = ask(st, "Halo")
    assert intent == "greeting" and "kota" in reply.lower(), f"S1 failed: {intent}"

    # 2. Search destination by city
    reply, out_df, intent, _, st = ask(st, "Carikan tempat wisata di Bandung")
    assert intent == "search_destination" and len(out_df) > 0 and st["location"] == "Bandung"

    # 3. Create itinerary (preserving city from context or explicit)
    st = new_chat()
    reply, out_df, intent, _, st = ask(st, "Buatkan itinerary 1 hari di Bandung")
    assert intent == "create_itinerary" and st["duration_days"] == 1 and st["location"] == "Bandung"
    assert set(out_df["hari"].unique()) == {"Hari 1"}

    # 4. Extend itinerary ("Ubah menjadi 2 hari" -> preserves Bandung)
    reply, out_df, intent, _, st = ask(st, "Ubah menjadi 2 hari")
    assert intent == "extend_itinerary" and st["duration_days"] == 2 and st["location"] == "Bandung"
    assert set(out_df["hari"].unique()) == {"Hari 1", "Hari 2"}

    # 5. Extend itinerary relative ("tambah 1 hari lagi" -> 3 hari)
    reply, out_df, intent, _, st = ask(st, "tambah 1 hari lagi")
    assert intent == "extend_itinerary" and st["duration_days"] == 3 and st["location"] == "Bandung"
    assert set(out_df["hari"].unique()) == {"Hari 1", "Hari 2", "Hari 3"}

    # 6. Shorten itinerary ("Kurangi menjadi 1 hari")
    reply, out_df, intent, _, st = ask(st, "Kurangi menjadi 1 hari")
    assert intent == "shorten_itinerary" and st["duration_days"] == 1 and st["location"] == "Bandung"
    assert set(out_df["hari"].unique()) == {"Hari 1"}

    # 7. Mix category in itinerary ("Buat itinerary 2 hari di Yogyakarta dengan wisata alam dan sejarah")
    st = new_chat()
    reply, out_df, intent, _, st = ask(st, "Buat itinerary 2 hari di Yogyakarta dengan wisata alam dan sejarah")
    assert intent == "create_itinerary" and st["location"] == "Yogyakarta"
    assert set(st["categories"]) == {"alam", "sejarah"}
    assert len(out_df) >= 4

    # 8. Modify specific day category ("Hari kedua khusus wisata alam") -> preserves Hari 1
    h1_before = list(out_df[out_df["hari"] == "Hari 1"]["destination"])
    reply, out_df, intent, _, st = ask(st, "Hari kedua khusus wisata alam")
    assert intent == "modify_itinerary" and st["location"] == "Yogyakarta"
    h1_after = list(out_df[out_df["hari"] == "Hari 1"]["destination"])
    assert h1_before == h1_after, "Hari 1 harus dipertahankan saat Hari 2 diubah!"

    # 9. Add destination to specific day ("Tambahkan 2 tempat lagi di hari pertama")
    reply, out_df, intent, _, st = ask(st, "Tambahkan 2 tempat lagi di hari pertama")
    assert intent == "add_destination"
    h1_count = len(out_df[out_df["hari"] == "Hari 1"])
    assert h1_count == len(h1_before) + 2, f"Expected {len(h1_before)+2}, got {h1_count}"

    # 10. Remove destination by name ("Hapus <nama>")
    target_to_remove = out_df.iloc[0]["destination"]
    reply, out_df, intent, _, st = ask(st, f"Hapus {target_to_remove}")
    assert intent == "remove_destination"
    assert target_to_remove not in out_df["destination"].tolist()

    # 11. Replace last destination ("Ganti destinasi terakhir dengan wisata sejarah")
    last_before = out_df.iloc[-1]["destination"]
    reply, out_df, intent, _, st = ask(st, "Ganti destinasi terakhir dengan wisata sejarah")
    assert intent == "replace_destination"
    assert out_df.iloc[-1]["destination"] != last_before

    # 12. Complaint about specific day ("saya tidak cocok dengan hari ke 2")
    h2_before = set(out_df[out_df["hari"] == "Hari 2"]["destination"])
    reply, out_df, intent, _, st = ask(st, "saya tidak cocok dengan hari ke 2")
    assert intent == "replace_destination"
    h2_after = set(out_df[out_df["hari"] == "Hari 2"]["destination"])
    assert h2_before.isdisjoint(h2_after), "Hari 2 harus diganti dengan destinasi baru!"

    # 13. Change budget ("Buat ulang dengan budget Rp500.000") -> preserves location & duration
    reply, out_df, intent, _, st = ask(st, "Buat ulang dengan budget Rp500.000")
    assert intent == "change_budget" and st["budget"] == 500000 and st["location"] == "Yogyakarta"

    # 14. Change location ("Pindah ke Bali") -> preserves duration & rebuilds itinerary
    reply, out_df, intent, _, st = ask(st, "Pindah ke Bali")
    assert intent == "change_location" and st["location"] == "Bali" and st["duration_days"] == 2
    assert len(out_df) > 0

    # 15. Mix category search ("Campurkan semua kategori wisata")
    st2 = new_chat()
    _, _, _, _, st2 = ask(st2, "Bandung")
    reply, out_df, intent, _, st2 = ask(st2, "Campurkan semua kategori wisata")
    assert intent == "mix_category" and len(st2["categories"]) >= 5 and len(out_df) > 0

    # 16. Keep existing + add more ("Pertahankan tempat yang sudah ada, tetapi tambahkan destinasi lain")
    st3 = new_chat()
    _, out_df, _, _, st3 = ask(st3, "Buat itinerary 2 hari di Bandung")
    existing = set(out_df["destination"].tolist())
    reply, out_df, intent, _, st3 = ask(st3, "Pertahankan tempat yang sudah ada, tetapi tambahkan destinasi lain")
    assert intent == "add_destination"
    assert existing.issubset(set(out_df["destination"].tolist())), "Tempat lama harus tetap ada!"
    assert len(out_df) > len(existing)

    # 17. Context preservation across single-slot update
    st4 = new_chat()
    _, _, _, _, st4 = ask(st4, "Buat itinerary 2 hari di Bandung wisata alam dan kuliner")
    _, _, _, _, st4 = ask(st4, "ubah jadi 3 hari")
    assert st4["location"] == "Bandung" and set(st4["categories"]) == {"alam", "kuliner"} and st4["duration_days"] == 3

    # 18. Typo tolerance ("bandng", "alamm", "initery 2 hari")
    st5 = new_chat()
    _, out_df, _, _, st5 = ask(st5, "bandng")
    assert st5["location"] == "Bandung" and len(out_df) > 0
    _, out_df, _, _, st5 = ask(st5, "alamm")
    assert st5["categories"] == ["alam"]
    _, out_df, intent, _, st5 = ask(st5, "initery 2 hari")
    assert intent == "create_itinerary" and st5["location"] == "Bandung" and st5["duration_days"] == 2

    # 19. No duplicate destinations in itinerary
    all_dests = out_df["destination"].tolist()
    assert len(all_dests) == len(set(all_dests)), "Itinerary tidak boleh mengandung destinasi duplikat!"

    # 20. Missing info honesty check ("Informasi belum tersedia", never fabricated)
    sample_row = df[df["entrance_fee"].isna()].iloc[0]
    detail_txt = format_destination_detail(sample_row)
    assert "Informasi belum tersedia" in detail_txt

    # 21. Slot filling extraction check (number_of_people, budget, day_number)
    slots = extract_slots("buat itinerary 3 hari di Bali untuk 4 orang budget 1.5 juta hari kedua khusus pantai")
    assert slots["location"] == "Bali"
    assert slots["duration_days"] == 3
    assert slots["number_of_people"] == 4
    assert slots["budget"] == 1500000
    assert slots["day_number"] == 2
    assert "pantai" in slots["categories"]

    # 22. Empty dataset error handling
    empty_agent = TravelMateAgent(df.iloc[0:0], classifier)
    err_reply, _, err_intent, _, _ = empty_agent.handle_message("Halo", new_chat(), backend=backend)
    assert err_intent == "error" and "kosong" in err_reply.lower()

    # === 10 MANDATORY DESTINATION COUNT & CATEGORY MODIFICATION TESTS ===
    # C1. Hari 1 dari 3 destinasi menjadi 1 (Hari 2 tetap 3)
    sc = new_chat()
    _, out_df, _, _, sc = ask(sc, "Buat itinerary 2 hari di Bandung wisata pegunungan")
    assert len(sc["itinerary"][1]) == 3 and len(sc["itinerary"][2]) == 3
    h2_keep = [x["destination"] for x in sc["itinerary"][2]]
    reply, out_df, intent, _, sc = ask(sc, "Hari 1 cukup 1 tempat.")
    assert intent == "modify_itinerary"
    assert len(sc["itinerary"][1]) == 1, f"C1: expected 1, got {len(sc['itinerary'][1])}"
    assert [x["destination"] for x in sc["itinerary"][2]] == h2_keep, "C1: Hari 2 tidak boleh berubah!"

    # C2. Hari 2 dari 3 destinasi menjadi 1 (Hari 1 tetap 1)
    reply, out_df, intent, _, sc = ask(sc, "Hari 2 cukup 1 tempat.")
    assert len(sc["itinerary"][2]) == 1 and len(sc["itinerary"][1]) == 1

    # C3. Exact bug report: Hari 1 dan Hari 2 masing-masing menjadi 1 gunung
    sc3 = new_chat()
    _, out_df, _, _, sc3 = ask(sc3, "Buat itinerary 2 hari di Bandung wisata gunung")
    assert len(sc3["itinerary"][1]) == 3 and len(sc3["itinerary"][2]) == 3
    reply, out_df, intent, _, sc3 = ask(sc3, "Jadikan hari 1 hanya 1 gunung dan hari ke 2 hanya 1 gunung saja.")
    assert intent == "modify_itinerary"
    assert len(sc3["itinerary"][1]) == 1 and len(out_df[out_df["hari"] == "Hari 1"]) == 1
    assert len(sc3["itinerary"][2]) == 1 and len(out_df[out_df["hari"] == "Hari 2"]) == 1
    assert "1 destinasi" in reply

    # C4. Hari 1 menjadi 2 dan Hari 2 menjadi 3 ("Hari 1 dua tempat, hari 2 tiga tempat.")
    reply, out_df, intent, _, sc3 = ask(sc3, "Hari 1 dua tempat, hari 2 tiga tempat.")
    assert len(sc3["itinerary"][1]) == 2 and len(sc3["itinerary"][2]) == 3

    # C5. Semua hari dibatasi menjadi 1 destinasi ("Setiap hari cukup 1 destinasi.")
    reply, out_df, intent, _, sc3 = ask(sc3, "Setiap hari cukup 1 destinasi.")
    assert len(sc3["itinerary"][1]) == 1 and len(sc3["itinerary"][2]) == 1

    # C6. Mengubah jumlah tanpa mengubah kategori ("Hari 1 hanya 2 tempat")
    sc6 = new_chat()
    _, _, _, _, sc6 = ask(sc6, "Buat itinerary 2 hari di Bandung wisata gunung")
    reply, out_df, _, _, sc6 = ask(sc6, "Hari 1 hanya 2 tempat")
    assert len(sc6["itinerary"][1]) == 2
    assert sc6["categories"] == ["pegunungan"]

    # C7. Mengubah kategori tanpa mengubah jumlah ("Hari 1 khusus sejarah")
    sc7 = new_chat()
    _, _, _, _, sc7 = ask(sc7, "Buat itinerary 2 hari di Bandung wisata gunung")
    _, _, _, _, sc7 = ask(sc7, "Hari 1 cukup 2 tempat")
    assert len(sc7["itinerary"][1]) == 2
    reply, out_df, _, _, sc7 = ask(sc7, "Hari 1 khusus sejarah")
    assert len(sc7["itinerary"][1]) == 2, "C7: jumlah Hari 1 harus tetap 2 saat hanya kategori diubah!"

    # C8. Mengubah kategori sekaligus jumlah ("Hari pertama 2 gunung dan hari kedua 1 sejarah.")
    sc8 = new_chat()
    _, _, _, _, sc8 = ask(sc8, "Buat itinerary 2 hari di Bandung")
    reply, out_df, _, _, sc8 = ask(sc8, "Hari pertama 2 gunung dan hari kedua 1 sejarah.")
    assert sum(1 for x in sc8["itinerary"][1] if x["category"] in ("peak", "viewpoint", "volcano")) == 2
    assert any(x["category"] in ("monument", "memorial", "archaeological_site", "castle", "ruins", "fort", "historic") for x in sc8["itinerary"][2])

    # C9. Mempertahankan hari yang tidak disebutkan (3 hari, ubah Hari 2 saja -> Hari 1 & 3 utuh)
    sc9 = new_chat()
    _, _, _, _, sc9 = ask(sc9, "Buat itinerary 3 hari di Bandung")
    h1_orig = [x["destination"] for x in sc9["itinerary"][1]]
    h3_orig = [x["destination"] for x in sc9["itinerary"][3]]
    reply, out_df, _, _, sc9 = ask(sc9, "Hari 2 cukup 1 tempat.")
    assert len(sc9["itinerary"][2]) == 1
    assert [x["destination"] for x in sc9["itinerary"][1]] == h1_orig
    assert [x["destination"] for x in sc9["itinerary"][3]] == h3_orig

    # C10. Dataset tidak memiliki cukup destinasi (minta 50 tempat di Palembang yang hanya punya ~32)
    sc10 = new_chat()
    _, _, _, _, sc10 = ask(sc10, "Buat itinerary 1 hari di Palembang")
    reply, out_df, _, _, sc10 = ask(sc10, "Hari 1 50 tempat")
    assert len(sc10["itinerary"][1]) < 50
    assert "keterbatasan data" in reply.lower() or "hanya tersedia" in reply.lower()

    # === 8 QUANTITY & SEARCH LIMIT VALIDATION TESTS ===
    # Q1. Satu gunung saja ("Saya ingin hanya 1 gunung saja" / "Rekomendasikan 1 gunung di Bandung.")
    sq1 = new_chat()
    reply, out_df, _, _, sq1 = ask(sq1, "Rekomendasikan 1 gunung di Bandung.")
    assert len(out_df) == 1, f"Q1 expected 1, got {len(out_df)}"
    assert sq1["location"] == "Bandung" and sq1["categories"] == ["pegunungan"]

    sq1b = new_chat()
    _, _, _, _, sq1b = ask(sq1b, "Bandung")
    reply, out_df, _, _, sq1b = ask(sq1b, "Saya ingin hanya 1 gunung saja.")
    assert len(out_df) == 1, f"Q1b expected 1, got {len(out_df)}"

    # Q2. Dua gunung saja ("Cukup dua destinasi gunung saja di Bandung")
    sq2 = new_chat()
    reply, out_df, _, _, sq2 = ask(sq2, "Cukup dua destinasi gunung saja di Bandung")
    assert len(out_df) == 2, f"Q2 expected 2, got {len(out_df)}"

    # Q3. Maksimal tiga destinasi ("Maksimal 3 gunung di Bandung")
    sq3 = new_chat()
    reply, out_df, _, _, sq3 = ask(sq3, "Maksimal 3 gunung di Bandung")
    assert 1 <= len(out_df) <= 3, f"Q3 expected <= 3, got {len(out_df)}"

    # Q4. Minimal dua destinasi ("Minimal 2 gunung di Bandung")
    sq4 = new_chat()
    reply, out_df, _, _, sq4 = ask(sq4, "Minimal 2 gunung di Bandung")
    assert len(out_df) >= 2, f"Q4 expected >= 2, got {len(out_df)}"

    # Q5. Tambah satu destinasi pada hasil rekomendasi sebelumnya ("Tambahkan satu lagi.")
    reply, out_df_added, intent, _, sq1 = ask(sq1, "Tambahkan satu lagi.")
    assert intent == "add_destination"
    assert len(out_df_added) == 2, f"Q5 expected 2 after adding 1 to 1, got {len(out_df_added)}"
    assert out_df_added["destination"].nunique() == 2

    # Q6. Kurangi menjadi satu destinasi ("Ganti menjadi satu saja.")
    reply, out_df_reduced, _, _, sq1 = ask(sq1, "Ganti menjadi satu saja.")
    assert len(out_df_reduced) == 1, f"Q6 expected 1 after reducing from 2, got {len(out_df_reduced)}"

    # Q7. Satu destinasi pada setiap hari itinerary ("Hari 1 hanya 1 gunung" / "Setiap hari cukup 1 destinasi")
    sq7 = new_chat()
    _, _, _, _, sq7 = ask(sq7, "Buat itinerary 2 hari di Bandung wisata gunung")
    reply, out_df, _, _, sq7 = ask(sq7, "Setiap hari cukup 1 destinasi.")
    assert len(sq7["itinerary"][1]) == 1 and len(sq7["itinerary"][2]) == 1

    # Q8. Jumlah destinasi berbeda untuk setiap hari ("Hari 1 satu tempat, hari 2 dua tempat.")
    reply, out_df, _, _, sq7 = ask(sq7, "Hari 1 satu tempat, hari 2 dua tempat.")
    assert len(sq7["itinerary"][1]) == 1 and len(sq7["itinerary"][2]) == 2

    # === 5 MANDATORY CATEGORY-SPECIFIC QUANTITY CONSTRAINT TESTS ===
    # K1. Exact bug report: Hari 1 has [Gunung Leutik (peak), Dago Car Free Day (attraction), Gunung Canggok (peak)]
    # User says "1 gunung saja" -> Gunung Canggok removed, Dago Car Free Day PRESERVED!
    sk1 = new_chat()
    sk1["location"] = "Bandung"
    sk1["duration_days"] = 1
    sk1["itinerary"] = {
        1: [
            {"osm_id": "node/1", "destination": "Gunung Leutik", "category": "peak", "city": "Bandung"},
            {"osm_id": "node/2", "destination": "Dago Car Free Day", "category": "attraction", "city": "Bandung"},
            {"osm_id": "node/3", "destination": "Gunung Canggok", "category": "peak", "city": "Bandung"},
        ]
    }
    reply, out_df, intent, _, sk1 = ask(sk1, "1 gunung saja")
    assert intent == "modify_itinerary"
    names_k1 = [x["destination"] for x in sk1["itinerary"][1]]
    assert names_k1 == ["Gunung Leutik", "Dago Car Free Day"], f"K1 failed: {names_k1}"

    # K2. "2 gunung saja" -> 2 gunung kept/fetched AND non-gunung preserved
    sk2 = new_chat()
    sk2["location"] = "Bandung"
    sk2["duration_days"] = 1
    sk2["itinerary"] = {
        1: [
            {"osm_id": "node/1", "destination": "Gunung Leutik", "category": "peak", "city": "Bandung"},
            {"osm_id": "node/2", "destination": "Dago Car Free Day", "category": "attraction", "city": "Bandung"},
        ]
    }
    reply, out_df, intent, _, sk2 = ask(sk2, "2 gunung saja")
    names_k2 = [x["destination"] for x in sk2["itinerary"][1]]
    assert "Dago Car Free Day" in names_k2, "K2: Dago Car Free Day must be preserved!"
    assert len(sk2["itinerary"][1]) == 3, f"K2 expected 2 gunung + 1 non-gunung = 3, got {len(sk2['itinerary'][1])}"

    # K3. "Hari 1 hanya 1 gunung dan hari 2 hanya 2 gunung" -> preserves other categories on both days
    sk3 = new_chat()
    sk3["location"] = "Bandung"
    sk3["duration_days"] = 2
    sk3["itinerary"] = {
        1: [
            {"osm_id": "node/1", "destination": "Gunung Leutik", "category": "peak", "city": "Bandung"},
            {"osm_id": "node/2", "destination": "Dago Car Free Day", "category": "attraction", "city": "Bandung"},
            {"osm_id": "node/3", "destination": "Gunung Canggok", "category": "peak", "city": "Bandung"},
        ],
        2: [
            {"osm_id": "node/4", "destination": "Museum Geologi", "category": "museum", "city": "Bandung"},
            {"osm_id": "node/5", "destination": "Gunung Karang", "category": "peak", "city": "Bandung"},
            {"osm_id": "node/6", "destination": "Gunung Gadung", "category": "peak", "city": "Bandung"},
            {"osm_id": "node/7", "destination": "Gunung Kerud", "category": "peak", "city": "Bandung"},
        ],
    }
    reply, out_df, intent, _, sk3 = ask(sk3, "Hari 1 hanya 1 gunung dan hari 2 hanya 2 gunung")
    h1_names = [x["destination"] for x in sk3["itinerary"][1]]
    h2_names = [x["destination"] for x in sk3["itinerary"][2]]
    assert h1_names == ["Gunung Leutik", "Dago Car Free Day"], f"K3 H1 failed: {h1_names}"
    assert "Museum Geologi" in h2_names and len(h2_names) == 3, f"K3 H2 failed: {h2_names}"

    # K4. "Semua kategori cukup 1 destinasi" -> 1 per category per day
    sk4 = new_chat()
    sk4["location"] = "Bandung"
    sk4["duration_days"] = 1
    sk4["itinerary"] = {
        1: [
            {"osm_id": "node/1", "destination": "Gunung Leutik", "category": "peak", "city": "Bandung"},
            {"osm_id": "node/2", "destination": "Dago Car Free Day", "category": "attraction", "city": "Bandung"},
            {"osm_id": "node/3", "destination": "Gunung Canggok", "category": "peak", "city": "Bandung"},
            {"osm_id": "node/4", "destination": "Museum Geologi", "category": "museum", "city": "Bandung"},
        ]
    }
    reply, out_df, intent, _, sk4 = ask(sk4, "Semua kategori cukup 1 destinasi")
    names_k4 = [x["destination"] for x in sk4["itinerary"][1]]
    assert names_k4 == ["Gunung Leutik", "Dago Car Free Day", "Museum Geologi"], f"K4 failed: {names_k4}"

    # K5. "Semua destinasi cukup 1 saja" -> entire itinerary limited to 1 destination overall
    reply, out_df, intent, _, sk3 = ask(sk3, "Semua destinasi cukup 1 saja")
    assert len(out_df) == 1, f"K5 expected 1 total destination, got {len(out_df)}"

    # === 10+ MASTER PROMPT SCENARIO TESTS (SLANG, KNOWLEDGE, SOCIAL TREND) ===
    # A. Bahasa gaul & negasi preservation
    sn1 = normalize_slang("Bro, rekomen tempat healing yg nggak terlalu rame dong")
    assert "tidak" in sn1["normalized_text"] and sn1["has_negation"] is True
    assert "relaksasi" in sn1["preferences_inferred"] and "tidak_ramai" in sn1["preferences_inferred"]

    sn2 = normalize_slang("Tempat ngadem di Bandung di mana?")
    assert "sejuk" in sn2["preferences_inferred"]

    sa1 = new_chat()
    reply, out_df, intent, _, sa1 = ask(sa1, "Tempat ngadem di Bandung di mana?")
    assert sa1["location"] == "Bandung" and len(out_df) > 0

    sa2 = new_chat()
    reply, out_df, intent, _, sa2 = ask(sa2, "Wisata yg worth it buat weekend di Bali")
    assert sa2["location"] == "Bali" and len(out_df) > 0

    sa3 = new_chat()
    reply, out_df, intent, _, sa3 = ask(sa3, "Ada wisata yg adem di Yogyakarta ga?")
    assert sa3["location"] == "Yogyakarta" and len(out_df) > 0

    # E. Destination Knowledge Engine + Follow-up Memory
    se = new_chat()
    reply, out_df, intent, _, se = ask(se, "Informasi wisata Kawah Putih")
    assert intent == "show_destination_detail" and se["last_destination"] == "Kawah Putih"
    assert "Kawah Putih" in reply and "Sumber:" in reply

    reply, _, intent, _, se = ask(se, "Kawah Putih Ciwidey ada di mana?")
    assert intent == "ask_destination_location" and "Ciwidey" in reply

    reply, _, intent, _, se = ask(se, "Tiketnya brp?")
    assert intent == "ask_destination_ticket" and "Kawah Putih" in reply
    assert UNVERIFIED_MSG in reply  # Never fabricates ticket price!

    reply, _, intent, _, se = ask(se, "Jam bukanya sampai kapan?")
    assert intent == "ask_destination_opening_hours" and "Kawah Putih" in reply

    reply, _, intent, _, se = ask(se, "Apa saja fasilitasnya?")
    assert intent == "ask_destination_facilities" and "parkir" in reply.lower()

    reply, _, intent, _, se = ask(se, "Apa daya tariknya?")
    assert intent == "ask_destination_activity" and "kawah" in reply.lower()

    reply, _, intent, _, se = ask(se, "Bagaimana cara menuju ke sana?")
    assert intent == "ask_destination_access" and "Soreang" in reply

    # Entity alias resolution unit test
    ent = resolve_destination_entity("wisata kawah putih bandung", df)
    assert ent is not None and ent["name"] == "Kawah Putih"

    # F. Social Media & Public Trend Engine
    sf1 = new_chat()
    reply, out_df, intent, _, sf1 = ask(sf1, "Wisata yang lagi viral di TikTok di Bandung apa?")
    assert intent == "search_trending" and ("TikTok" in reply or "tren" in reply.lower())
    assert "Kawah Putih" in reply

    sf2 = new_chat()
    reply, out_df, intent, _, sf2 = ask(sf2, "Carikan hidden gem di Lombok")
    assert intent == "search_trending" and sf2["location"] == "Lombok"
    assert "Pantai Pink" in reply

    trend_unit = get_trending_recommendations(df, location="Bandung", preference="viral")
    assert len(trend_unit["items"]) > 0 and "status" in str(trend_unit["items"][0]["trend_status"]) or trend_unit["items"][0]["trend_status"]

    # G. Route Optimization (Haversine Nearest-Neighbor)
    from travelmate.itinerary_manager import compute_day_distance_km, optimize_itinerary_route
    sr = new_chat()
    _, _, _, _, sr = ask(sr, "Buat itinerary 2 hari di Bandung wisata alam dan sejarah")
    before_dist = compute_day_distance_km(sr["itinerary"][1])
    opt_itin, day_dists = optimize_itinerary_route(sr["itinerary"])
    assert day_dists[1] <= before_dist + 1e-6, "Optimized route distance must be <= unoptimized!"

    reply, out_df, intent, _, sr = ask(sr, "urutkan rute terdekat")
    assert intent == "modify_itinerary" and "Haversine" in reply
    assert len(out_df) > 0

    print(f"ALL 60 AUTOMATED SCENARIO TESTS PASSED! (Backend: {backend})")


if __name__ == "__main__":
    run_tests()
