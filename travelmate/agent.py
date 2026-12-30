from typing import Dict, Any, Tuple
import pandas as pd

from .slot_filling import extract_slots
from .intent import IntentClassifier, resolve_intent
from .recommender import search_destinations, format_destination_detail, recommend_with_preferences
from .destination_knowledge import resolve_destination_entity, answer_destination_question
from .social_recommendation import get_trending_recommendations
from .itinerary_manager import (
    create_itinerary,
    extend_itinerary,
    shorten_itinerary,
    set_day_category,
    set_destination_count,
    apply_category_quantity_constraint,
    apply_each_category_limit,
    apply_total_itinerary_limit,
    optimize_itinerary_route,
    add_to_itinerary,
    remove_from_itinerary,
    replace_in_itinerary,
    itinerary_to_dataframe,
    format_itinerary,
)


def create_initial_state() -> Dict[str, Any]:
    return {
        "location": None,
        "duration_days": None,
        "categories": [],
        "budget": None,
        "number_of_people": None,
        "travel_preferences": [],
        "selected_destinations": [],
        "excluded_destinations": [],
        "itinerary": {},
        "itinerary_history": [],
        "last_destination": None,
        "last_shown": [],
        "last_shown_df": [],
        "last_intent": None,
        "last_mode": None,
        "last_slang_trace": None,
    }


class TravelMateAgent:
    """Stateful Conversational AI Travel Agent with slot-filling and dynamic itinerary editing."""

    def __init__(self, destinations_df: pd.DataFrame, classifier: IntentClassifier):
        self.df = destinations_df
        self.classifier = classifier

    def handle_message(
        self,
        user_text: str,
        state: Dict[str, Any],
        backend: str = "TF-IDF + Logistic Regression",
    ) -> Tuple[str, pd.DataFrame, str, float, Dict[str, Any]]:
        if self.df.empty:
            return (
                "Dataset destinasi belum tersedia atau kosong. Pastikan file dataset sudah dimuat.",
                pd.DataFrame(),
                "error",
                0.0,
                state,
            )

        known_in_itin = [
            item["destination"]
            for items in (state.get("itinerary") or {}).values()
            for item in items
        ]
        known_names = list(set(known_in_itin) | set(state.get("last_shown") or []))

        slots = extract_slots(user_text, current_state=state, known_destinations=known_names)
        norm_for_ml = slots.get("normalized_text") or user_text
        ml_intent, ml_conf = self.classifier.predict_raw(norm_for_ml, backend)
        intent, conf = resolve_intent(user_text, ml_intent, ml_conf, slots, state)
        state["last_slang_trace"] = {
            "original": slots.get("original_text"),
            "normalized": slots.get("normalized_text"),
            "replacements": slots.get("slang_replacements"),
            "has_negation": slots.get("has_negation"),
        }

        # Preserve & selectively update slots (never wipe unrelated context!)
        if slots.get("location"):
            if state.get("location") and slots["location"] != state["location"]:
                state["excluded_destinations"] = []
                state["last_shown"] = []
            state["location"] = slots["location"]

        if slots.get("destination_name"):
            state["last_destination"] = slots["destination_name"]

        if slots.get("categories"):
            # Mix category: append new categories when user explicitly asks to mix/add category
            if intent == "mix_category" and state.get("categories"):
                merged = list(dict.fromkeys(state["categories"] + slots["categories"]))
                state["categories"] = merged
            elif intent not in ("modify_itinerary", "replace_destination", "add_destination"):
                state["categories"] = slots["categories"]

        if slots.get("budget") is not None:
            state["budget"] = slots["budget"]
        if slots.get("number_of_people") is not None:
            state["number_of_people"] = slots["number_of_people"]
        if slots.get("travel_preferences"):
            state["travel_preferences"] = list(set(state.get("travel_preferences", [])) | set(slots["travel_preferences"]))

        loc = state.get("location")
        cats = state.get("categories") or []
        budget = state.get("budget")
        excl = state.get("excluded_destinations") or []
        itin = state.get("itinerary") or {}
        state["last_intent"] = intent

        # 1. Greeting & General Question
        if intent == "greeting":
            state["last_mode"] = "greeting"
            return "Halo! 👋 Lagi pengen jalan-jalan ke kota mana nih?", pd.DataFrame(), intent, conf, state

        if intent == "general_question":
            if "terima" in user_text.lower() or "makasih" in user_text.lower() or "mksh" in user_text.lower():
                state["last_mode"] = "done"
                return "Sama-sama! Semoga perjalanannya menyenangkan.", pd.DataFrame(), intent, conf, state
            return (
                "Kamu bisa langsung sebutkan kota tujuan (mis. *Bandung*, *Bali*, *Yogyakarta*), "
                "lalu pilih kategori, buat itinerary, atau ubah sesuai keinginanmu.",
                pd.DataFrame(),
                intent,
                conf,
                state,
            )

        # 2. Destination Knowledge Engine (detail, location, ticket, hours, facilities, activity, tips, access)
        if intent in (
            "show_destination_detail",
            "ask_destination_location",
            "ask_destination_ticket",
            "ask_destination_opening_hours",
            "ask_destination_facilities",
            "ask_destination_activity",
            "ask_destination_tips",
            "ask_destination_access",
        ):
            query_target = slots.get("destination_name") or user_text
            entity = resolve_destination_entity(query_target, self.df, last_destination=state.get("last_destination"))
            if entity:
                state["last_destination"] = entity["name"]
                out_df = pd.DataFrame([{
                    "destination": entity["name"],
                    "category": entity.get("category"),
                    "city": entity.get("city"),
                    "province": entity.get("province"),
                    "address": entity.get("address"),
                    "opening_hours": entity.get("opening_hours"),
                    "entrance_fee": entity.get("entrance_fee"),
                    "latitude": entity.get("latitude"),
                    "longitude": entity.get("longitude"),
                    "source_url": entity.get("source_url"),
                }])
            else:
                out_df = pd.DataFrame()
            ans = answer_destination_question(entity, intent)
            return ans, out_df, intent, conf, state

        # 2b. Social Media & Public Trend Engine
        if intent == "search_trending":
            trend_res = get_trending_recommendations(
                self.df,
                location=loc,
                preference=slots.get("popularity_preference"),
                limit=5,
            )
            items = trend_res["items"]
            if not items:
                return (
                    f"{trend_res['api_notice']}\n\nBelum cukup data tren untuk wilayah **{loc or 'Indonesia'}**.",
                    pd.DataFrame(),
                    intent,
                    conf,
                    state,
                )
            lines = [f"🔥 **Rekomendasi Tren & Destinasi Populer** ({loc or 'Indonesia'}):", f"_{trend_res['api_notice']}_\n"]
            for it in items:
                lines.append(
                    f"- **{it['destination']}** ({it['city']}) — Status: `{it['trend_status']}` | {it['reason']} "
                    f"([Sumber]({it['source_url']}), {it['published_at']})"
                )
            matched_df = trend_res["matched_df"]
            if not matched_df.empty:
                state["last_shown"] = matched_df["destination"].dropna().tolist()
                state["last_shown_df"] = matched_df.to_dict(orient="records")
            return "\n".join(lines), matched_df, intent, conf, state

        # 3. Extend / Shorten Itinerary
        if intent in ("extend_itinerary", "shorten_itinerary"):
            if not itin:
                return "Belum ada itinerary aktif untuk diubah. Sebutkan dulu kota dan durasinya, misalnya *'itinerary 2 hari di Bandung'*.", pd.DataFrame(), intent, conf, state
            cur_days = max(itin.keys())
            if slots.get("delta_days") is not None:
                target_days = max(1, min(7, cur_days + slots["delta_days"]))
            elif slots.get("duration_days") is not None:
                target_days = slots["duration_days"]
            else:
                target_days = min(7, cur_days + 1) if intent == "extend_itinerary" else max(1, cur_days - 1)

            if target_days > cur_days:
                new_itin = extend_itinerary(self.df, itin, target_days, loc, cats, budget, excl)
                action_msg = f"Durasi diperpanjang dari **{cur_days} hari** menjadi **{target_days} hari** di **{loc}** (tempat sebelumnya tetap dipertahankan):"
            elif target_days < cur_days:
                new_itin = shorten_itinerary(itin, target_days)
                action_msg = f"Durasi dikurangi dari **{cur_days} hari** menjadi **{target_days} hari** di **{loc}**:"
            else:
                new_itin = itin
                action_msg = f"Durasi tetap **{cur_days} hari** di **{loc}**:"

            state["duration_days"] = target_days
            state["itinerary"] = new_itin
            state["selected_destinations"] = [x["destination"] for items in new_itin.values() for x in items]
            state["last_mode"] = "itinerary"
            out_df = itinerary_to_dataframe(new_itin)
            return f"{action_msg}\n\n{format_itinerary(new_itin)}", out_df, intent, conf, state

        # 4b. Route optimization on active itinerary ("urutkan rute terdekat" / "optimasi rute")
        if itin and any(p in user_text.lower() for p in ["rute terdekat", "optimasi rute", "urutkan rute", "paling dekat"]):
            opt_itin, day_dists = optimize_itinerary_route(itin)
            state["itinerary"] = opt_itin
            state["selected_destinations"] = [x["destination"] for items in opt_itin.values() for x in items]
            state["last_mode"] = "itinerary"
            out_df = itinerary_to_dataframe(opt_itin)
            total_km = sum(day_dists.values())
            return (
                f"Rute itinerary di **{loc}** sudah diurutkan berdasarkan jarak Haversine terdekat (total estimasi ~{total_km:.1f} km):\n\n{format_itinerary(opt_itin)}",
                out_df,
                "modify_itinerary",
                max(conf, 0.92),
                state,
            )

        # 4. Modify specific day(s) in itinerary (count, category, or both)
        if intent == "modify_itinerary":
            if not itin:
                return "Belum ada itinerary aktif. Buat dulu misalnya *'buat itinerary 2 hari di Bandung'*.", pd.DataFrame(), intent, conf, state

            day_rules = slots.get("day_rules") or []
            new_itin = {d: list(items) for d, items in itin.items()}
            change_notes = []
            shortfalls = []

            if day_rules:
                expanded_rules = []
                for rule in day_rules:
                    if rule.get("apply_all_days"):
                        for d in sorted(new_itin.keys()):
                            r_copy = dict(rule)
                            r_copy["day_number"] = d
                            expanded_rules.append(r_copy)
                    else:
                        expanded_rules.append(rule)

                for rule in expanded_rules:
                    d_num = rule.get("day_number")
                    if d_num not in new_itin:
                        continue
                    rule_cats = rule.get("categories") or cats
                    op = rule.get("operation")
                    req_count = rule.get("destination_count")

                    if op == "set_destination_count" and req_count is not None:
                        rule_specific_cats = rule.get("categories") or []
                        if rule_specific_cats:
                            # Category-specific quantity constraint: preserve other categories on this day!
                            for r_cat in rule_specific_cats:
                                new_itin, c_info = apply_category_quantity_constraint(
                                    self.df,
                                    new_itin,
                                    day_number=d_num,
                                    category=r_cat,
                                    requested_count=req_count,
                                    location=loc,
                                    budget=budget,
                                    exclude=excl,
                                )
                                d_stat = c_info["days"].get(d_num, {})
                                actual_c = d_stat.get("actual_category_count", 0)
                                change_notes.append(
                                    f"Hari {d_num} kategori **{r_cat}** diatur menjadi **{actual_c} destinasi** (kategori lain tetap dipertahankan)"
                                )
                                if d_stat.get("shortfall", 0) > 0:
                                    shortfalls.append(
                                        f"Hari {d_num} kategori {r_cat} hanya tersedia **{actual_c}** dari **{req_count}** destinasi"
                                    )
                        else:
                            new_itin, info = set_destination_count(
                                self.df,
                                new_itin,
                                day_number=d_num,
                                count=req_count,
                                location=loc,
                                categories=cats,
                                budget=budget,
                                exclude=excl,
                            )
                            actual = len(new_itin.get(d_num, []))
                            change_notes.append(f"Hari {d_num} diatur menjadi **{actual} destinasi**")
                            if info["shortfall"] > 0:
                                shortfalls.append(
                                    f"Hari {d_num} hanya tersedia **{actual}** dari **{req_count}** destinasi yang diminta di dataset"
                                )
                    else:
                        new_itin = set_day_category(self.df, new_itin, d_num, rule_cats, loc, budget, excl)
                        cat_str = ", ".join(rule_cats) if rule_cats else "campuran"
                        change_notes.append(f"Hari {d_num} difokuskan ke kategori **{cat_str}** ({len(new_itin.get(d_num, []))} destinasi)")
            elif slots.get("quantity_scope") == "all_categories_each":
                req_cnt = slots.get("requested_count") or 1
                new_itin = apply_each_category_limit(new_itin, count=req_cnt)
                change_notes.append(f"Setiap kategori dibatasi maksimal **{req_cnt} destinasi** per hari")
            elif slots.get("quantity_scope") == "total_itinerary":
                req_cnt = slots.get("requested_count") or 1
                new_itin = apply_total_itinerary_limit(new_itin, total_count=req_cnt)
                change_notes.append(f"Seluruh itinerary dibatasi menjadi **{len(itinerary_to_dataframe(new_itin))} destinasi** secara keseluruhan")
            elif slots.get("quantity_scope") == "category" and slots.get("categories"):
                req_cnt = slots.get("requested_count") or 1
                target_day = slots.get("day_number")
                for r_cat in slots["categories"]:
                    new_itin, c_info = apply_category_quantity_constraint(
                        self.df,
                        new_itin,
                        day_number=target_day,
                        category=r_cat,
                        requested_count=req_cnt,
                        location=loc,
                        budget=budget,
                        exclude=excl,
                    )
                scope_lbl = f"Hari {target_day}" if target_day else "setiap hari"
                change_notes.append(
                    f"Kategori **{', '.join(slots['categories'])}** pada {scope_lbl} dibatasi menjadi **{req_cnt} destinasi** (destinasi kategori lain tetap dipertahankan)"
                )
            else:
                day_num = slots.get("day_number") or 1
                day_cats = slots.get("categories") or cats
                new_itin = set_day_category(self.df, new_itin, day_num, day_cats, loc, budget, excl)
                cat_str = ", ".join(day_cats) if day_cats else "campuran"
                change_notes.append(f"Hari {day_num} difokuskan ke kategori **{cat_str}**")

            state["itinerary"] = new_itin
            state["selected_destinations"] = [x["destination"] for items in new_itin.values() for x in items]
            state["last_shown"] = list(state["selected_destinations"])
            state["last_mode"] = "itinerary"
            out_df = itinerary_to_dataframe(new_itin)

            summary = f"Itinerary **{loc}** diperbarui: " + "; ".join(change_notes) + "."
            if shortfalls:
                summary += "\n\n⚠️ **Catatan keterbatasan data:** " + "; ".join(shortfalls) + "."

            return (
                f"{summary}\n\n{format_itinerary(new_itin)}",
                out_df,
                intent,
                conf,
                state,
            )

        # 5. Add destination(s) to existing itinerary OR to previous search recommendations
        if intent == "add_destination":
            if not itin:
                last_records = state.get("last_shown_df") or []
                if last_records and (loc or cats):
                    add_n = slots.get("requested_count") or slots.get("add_count") or 1
                    add_cats = slots.get("categories") or cats
                    excl_all = list(set(excl) | {r["destination"] for r in last_records})
                    extra_df = search_destinations(
                        self.df, location=loc, categories=add_cats, budget=budget, exclude=excl_all, limit=add_n
                    )
                    if extra_df.empty:
                        return (
                            f"Tidak ada destinasi tambahan yang cocok di **{loc or ''}** untuk kriteria tersebut.",
                            pd.DataFrame(last_records),
                            intent,
                            conf,
                            state,
                        )
                    combined_df = pd.concat([pd.DataFrame(last_records), extra_df], ignore_index=True).drop_duplicates(subset=["destination"])
                    state["last_shown"] = combined_df["destination"].tolist()
                    state["last_shown_df"] = combined_df.to_dict(orient="records")
                    state["last_mode"] = "city_category" if add_cats else "city_only"
                    added_names = extra_df["destination"].tolist()
                    return (
                        f"Menambahkan **{len(added_names)}** destinasi lagi ({', '.join(added_names)}). Total sekarang **{len(combined_df)}** tempat:",
                        combined_df,
                        intent,
                        conf,
                        state,
                    )
                return "Belum ada itinerary atau daftar rekomendasi aktif. Sebutkan dulu kota dan tujuannya ya.", pd.DataFrame(), intent, conf, state
            count = slots.get("add_count") or 1
            add_cats = slots.get("categories") or cats
            new_itin, added = add_to_itinerary(
                self.df, itin, loc, count=count, day_number=slots.get("day_number"),
                categories=add_cats, budget=budget, exclude=excl, dest_name=slots.get("destination_to_add"),
            )
            if not added:
                return f"Belum menemukan destinasi tambahan yang cocok di **{loc}** untuk kriteria tersebut.", pd.DataFrame(), intent, conf, state
            state["itinerary"] = new_itin
            state["selected_destinations"] = [x["destination"] for items in new_itin.values() for x in items]
            state["last_mode"] = "itinerary"
            out_df = itinerary_to_dataframe(new_itin)
            return (
                f"Berhasil menambahkan **{', '.join(added)}** ke itinerary **{loc}** (tempat sebelumnya tetap ada):\n\n{format_itinerary(new_itin)}",
                out_df,
                intent,
                conf,
                state,
            )

        # 6. Remove destination from itinerary
        if intent == "remove_destination":
            if not itin:
                return "Belum ada itinerary aktif untuk dihapus destinasinya.", pd.DataFrame(), intent, conf, state
            target = slots.get("destination_to_remove") or user_text
            new_itin, removed_name = remove_from_itinerary(itin, target)
            if not removed_name:
                return f"Destinasi '{target}' tidak ditemukan di itinerary saat ini.", itinerary_to_dataframe(itin), intent, conf, state
            state["excluded_destinations"] = list(set(excl) | {removed_name})
            state["itinerary"] = new_itin
            state["selected_destinations"] = [x["destination"] for items in new_itin.values() for x in items]
            state["last_mode"] = "itinerary"
            out_df = itinerary_to_dataframe(new_itin)
            return (
                f"**{removed_name}** sudah dihapus dari itinerary **{loc}**:\n\n{format_itinerary(new_itin)}",
                out_df,
                intent,
                conf,
                state,
            )

        # 7. Replace destination (in itinerary or search results)
        if intent == "replace_destination":
            if itin:
                rep_cats = slots.get("categories") or cats
                new_itin, old_list, new_list = replace_in_itinerary(
                    self.df, itin, loc,
                    target_dest=slots.get("destination_to_replace"),
                    day_number=slots.get("day_number"),
                    categories=rep_cats, budget=budget, exclude=excl,
                )
                if not new_list:
                    return f"Alternatif pengganti di **{loc}** sudah habis, coba ubah kategori atau kota lain.", itinerary_to_dataframe(itin), intent, conf, state
                state["excluded_destinations"] = list(set(excl) | set(old_list))
                state["itinerary"] = new_itin
                state["selected_destinations"] = [x["destination"] for items in new_itin.values() for x in items]
                state["last_mode"] = "itinerary"
                out_df = itinerary_to_dataframe(new_itin)
                return (
                    f"Siap! **{', '.join(old_list)}** diganti dengan **{', '.join(new_list)}**:\n\n{format_itinerary(new_itin)}",
                    out_df,
                    intent,
                    conf,
                    state,
                )

            # Replace search recommendation list
            state["excluded_destinations"] = list(set(excl) | set(state.get("last_shown") or []))
            res = search_destinations(self.df, location=loc, categories=cats, budget=budget, exclude=state["excluded_destinations"], limit=12)
            if res.empty:
                state["excluded_destinations"] = []
                return f"Semua destinasi yang cocok di **{loc}** sudah pernah ditampilkan. Mau coba kategori lain?", pd.DataFrame(), intent, conf, state
            state["last_shown"] = res["destination"].tolist()
            state["last_shown_df"] = res.to_dict(orient="records")
            state["last_mode"] = "city_category" if cats else "city_only"
            return f"Oke, ini pilihan destinasi lain di **{loc}** ({len(res)} tempat):", res, intent, conf, state

        # 8. Change budget or Change location (rebuild itinerary if active, preserving other slots)
        if intent in ("change_budget", "change_location"):
            if itin:
                days = state.get("duration_days") or max(itin.keys()) or 2
                new_itin = create_itinerary(self.df, location=loc, days=days, categories=cats, budget=budget, exclude=excl)
                if not new_itin:
                    return f"Belum ditemukan destinasi untuk **{loc}** dengan kriteria tersebut.", pd.DataFrame(), intent, conf, state
                state["duration_days"] = days
                state["itinerary"] = new_itin
                state["selected_destinations"] = [x["destination"] for items in new_itin.values() for x in items]
                state["last_mode"] = "itinerary"
                out_df = itinerary_to_dataframe(new_itin)
                info = f"Itinerary **{days} hari** diperbarui untuk **{loc}**"
                if budget is not None:
                    info += f" (budget Rp{budget:,})".replace(",", ".")
                if cats:
                    info += f" dengan kategori **{', '.join(cats)}**"
                return f"{info}:\n\n{format_itinerary(new_itin)}", out_df, intent, conf, state

        # 9. Create itinerary
        if intent == "create_itinerary":
            if not loc:
                return "Boleh! Mau dibuatkan itinerary untuk kota mana?", pd.DataFrame(), intent, conf, state
            days = slots.get("duration_days") or state.get("duration_days") or 2
            new_itin = create_itinerary(self.df, location=loc, days=days, categories=cats, budget=budget, exclude=excl)
            if not new_itin:
                return f"Belum ada destinasi yang cocok di **{loc}** untuk kategori tersebut.", pd.DataFrame(), intent, conf, state
            state["duration_days"] = days
            state["itinerary"] = new_itin
            state["selected_destinations"] = [x["destination"] for items in new_itin.values() for x in items]
            state["last_mode"] = "itinerary"
            out_df = itinerary_to_dataframe(new_itin)
            header = f"Ini rencana perjalanan **{days} hari** di **{loc}**"
            if cats:
                header += f" (kategori **{', '.join(cats)}**)"
            if budget is not None:
                header += f" dengan budget **Rp{budget:,}**".replace(",", ".")
            return f"{header}:\n\n{format_itinerary(new_itin)}", out_df, intent, conf, state

        # 10. Search / Recommend / Mix Category (with strict requested_count enforcement)
        if intent in ("search_destination", "search_category", "mix_category", "recommend_destination", "change_location", "change_budget"):
            if not loc and not cats:
                # If user only changed quantity on previous results ("Ganti menjadi satu saja")
                prev_records = state.get("last_shown_df") or []
                req_cnt = slots.get("requested_count")
                if prev_records and req_cnt is not None:
                    trimmed_df = pd.DataFrame(prev_records[:req_cnt])
                    state["last_shown"] = trimmed_df["destination"].tolist()
                    state["last_shown_df"] = trimmed_df.to_dict(orient="records")
                    return (
                        f"Oke, rekomendasi disesuaikan menjadi **{len(trimmed_df)}** destinasi:",
                        trimmed_df,
                        intent,
                        conf,
                        state,
                    )
                return "Mau cari wisata di kota mana nih?", pd.DataFrame(), intent, conf, state

            req_cnt = slots.get("requested_count")
            qty_mode = slots.get("quantity_mode")
            if qty_mode in ("exact", "max") and req_cnt is not None:
                limit = max(1, int(req_cnt))
            elif qty_mode == "min" and req_cnt is not None:
                limit = max(int(req_cnt), 5)
            else:
                limit = 12

            # Check user preferences (ngadem, healing, tidak terlalu rame, worth it, spot foto)
            prefs = state.get("travel_preferences") or []
            if (
                req_cnt is not None
                and qty_mode in ("exact", "max")
                and not slots.get("location")
                and not slots.get("categories")
                and state.get("last_shown_df")
            ):
                res = pd.DataFrame(state["last_shown_df"][:limit])
                pref_reasons = []
            elif prefs and not cats:
                res, pref_reasons = recommend_with_preferences(
                    self.df, location=loc, categories=cats, preferences=prefs, budget=budget, exclude=excl, limit=limit
                )
            else:
                res = search_destinations(self.df, location=loc, categories=cats, budget=budget, exclude=excl, limit=limit)
                pref_reasons = []

            # Enforce post-filtering limit strictly
            if qty_mode in ("exact", "max") and req_cnt is not None and len(res) > limit:
                res = res.head(limit).reset_index(drop=True)

            if res.empty:
                return (
                    f"Data destinasi tidak tersedia di **{loc or ''}** untuk kategori tersebut. "
                    "Saya tidak mengganti kategori atau lokasi secara otomatis; silakan coba kategori atau kota lain.",
                    pd.DataFrame(),
                    intent,
                    conf,
                    state,
                )

            state["last_shown"] = res["destination"].tolist()
            state["last_shown_df"] = res.to_dict(orient="records")
            state["itinerary"] = {}

            # Validate & build accurate response
            actual_cnt = len(res)
            shortfall_note = ""
            if qty_mode == "exact" and req_cnt is not None and actual_cnt < req_cnt:
                shortfall_note = f"\n\n⚠️ **Catatan:** Hanya tersedia **{actual_cnt}** dari **{req_cnt}** destinasi yang diminta di dataset."
            elif qty_mode == "min" and req_cnt is not None and actual_cnt < req_cnt:
                shortfall_note = f"\n\n⚠️ **Catatan:** Minimal diminta **{req_cnt}**, namun di dataset hanya tersedia **{actual_cnt}** destinasi."

            if actual_cnt == 1:
                msg = "Berikut **1** rekomendasi destinasi"
            else:
                msg = f"Ini **{actual_cnt}** rekomendasi tempat wisata"
            if loc:
                msg += f" di **{loc}**"
            if cats:
                msg += f" dengan kategori **{', '.join(cats)}**"
            msg += ":" + shortfall_note
            if pref_reasons:
                msg += "\n\n**Alasan rekomendasi:** " + " ".join(pref_reasons)

            if loc and not cats:
                state["last_mode"] = "city_only"
                msg += "\n\nMau pilih **kategori** tertentu (bisa digabung, mis. *alam dan kuliner*) atau sekalian dibuatkan **itinerary**?"
            elif loc and cats:
                state["last_mode"] = "city_category"
                msg += "\n\nMau sekalian saya susunkan **itinerary** perjalanannya?"
            else:
                state["last_mode"] = "category_only"
                msg += "\n\nMau cari di kota mana nih?"
            return msg, res, intent, conf, state

        # Fallback free keyword search
        kw_res = search_destinations(self.df, location=loc, keyword=user_text, limit=10)
        if not kw_res.empty:
            state["last_shown"] = kw_res["destination"].tolist()
            return f"Ditemukan {len(kw_res)} tempat yang cocok:", kw_res, intent, conf, state

        return "Boleh sebutkan kota tujuanmu dulu, misalnya *Bandung*, *Bali*, atau *Yogyakarta*?", pd.DataFrame(), intent, conf, state
