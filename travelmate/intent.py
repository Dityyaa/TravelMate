import os
import re
from typing import Dict, Any, Optional, Tuple
import joblib

from .config import INDOBERT_LITE_DIR, TFIDF_MODEL_PATH
from .slot_filling import (
    normalize_text,
    tokenize,
    fuzzy_any,
)

ITIN_KW = ["itinerary", "itinerari", "itinery", "initeri", "jadwal", "rencana", "rundown"]
EXTEND_KW = ["tambah", "perpanjang", "ekstra", "lanjut"]
SHORTEN_KW = ["kurangi", "kurangin", "potong", "persingkat"]
REMOVE_KW = ["hapus", "buang", "hilangkan", "keluarkan"]
REPLACE_KW = ["ganti", "tukar", "cocok", "komplen", "komplain", "bosen", "bosan", "skip"]
GREET_KW = ["halo", "hallo", "hai", "hello", "permisi", "selamat"]
THANKS_KW = ["makasih", "mksh", "terima", "thanks"]


class IntentClassifier:
    """Wrapper supporting both IndoBERT-lite (Transformer) and TF-IDF + Logistic Regression baseline."""

    def __init__(self):
        self.tfidf_model = None
        self.ib_tokenizer = None
        self.ib_model = None

        if os.path.exists(TFIDF_MODEL_PATH):
            try:
                self.tfidf_model = joblib.load(TFIDF_MODEL_PATH)
            except Exception:
                self.tfidf_model = None

        if os.path.exists(INDOBERT_LITE_DIR):
            try:
                import torch
                from transformers import BertTokenizer, AutoModelForSequenceClassification

                self.ib_tokenizer = BertTokenizer.from_pretrained(INDOBERT_LITE_DIR)
                self.ib_model = AutoModelForSequenceClassification.from_pretrained(INDOBERT_LITE_DIR)
                self.ib_model.eval()
            except Exception:
                self.ib_tokenizer = None
                self.ib_model = None

    def available_backends(self):
        backends = []
        if self.ib_model is not None:
            backends.append("IndoBERT-lite (indobenchmark/indobert-lite-base-p2)")
        if self.tfidf_model is not None:
            backends.append("TF-IDF + Logistic Regression")
        return backends

    def predict_raw(self, text: str, backend: str) -> Tuple[str, float]:
        if backend.startswith("IndoBERT") and self.ib_model is not None:
            import torch

            inputs = self.ib_tokenizer(text, return_tensors="pt", truncation=True, max_length=48)
            with torch.no_grad():
                logits = self.ib_model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).squeeze(0)
                conf, idx = torch.max(probs, dim=-1)
            return self.ib_model.config.id2label[int(idx.item())], float(conf.item())

        if self.tfidf_model is not None:
            intent = self.tfidf_model.predict([text])[0]
            conf = float(self.tfidf_model.predict_proba([text]).max())
            return intent, conf

        return "general_question", 0.0


def resolve_intent(
    text: str,
    ml_intent: str,
    ml_conf: float,
    slots: Dict[str, Any],
    state: Dict[str, Any],
) -> Tuple[str, float]:
    """Combine ML prediction with conversation context and extracted slots."""
    q = normalize_text(text)
    toks = tokenize(text)
    has_itin = bool(state.get("itinerary"))
    cur_days = state.get("duration_days") or (len(state["itinerary"]) if has_itin else 0)

    # 0. Day-specific or category-specific quantity modification on active itinerary
    if has_itin and (
        slots.get("day_rules")
        or (
            slots.get("quantity_scope") in ("category", "all_categories_each", "total_itinerary")
            and slots.get("quantity_mode") != "add"
            and not slots.get("location")
            and not slots.get("duration_days")
        )
    ):
        return "modify_itinerary", max(ml_conf, 0.94)

    # 0b. Quantity-based follow-up on search recommendations (when no active itinerary)
    if not has_itin and state.get("last_shown"):
        if slots.get("quantity_mode") == "add":
            return "add_destination", max(ml_conf, 0.90)
        if slots.get("requested_count") is not None and not slots.get("day_rules"):
            if slots.get("categories"):
                return "search_category", max(ml_conf, 0.90)
            return "recommend_destination", max(ml_conf, 0.90)

    # 1. Explicit budget change (check before generic 'ubah' -> replace_destination)
    if slots.get("budget") is not None and (
        has_itin or any(w in q for w in ["budget", "anggaran", "biaya", "uang", "buat ulang"])
    ):
        return "change_budget", max(ml_conf, 0.90)

    # 2. Explicit removal / replacement / addition
    if slots.get("destination_to_remove") or fuzzy_any(toks, REMOVE_KW, cutoff=0.78):
        if has_itin or slots.get("destination_to_remove"):
            return "remove_destination", max(ml_conf, 0.90)

    if (
        slots.get("destination_to_replace")
        or any(p in q for p in ["tidak cocok", "kurang cocok", "tidak suka", "kurang suka", "cari yang lain", "rekomendasi lain"])
        or fuzzy_any(toks, REPLACE_KW, cutoff=0.76)
    ):
        # "ubah jadi 3 hari" shouldn't be treated as replace_destination
        if not (slots.get("duration_days") or slots.get("delta_days")):
            if slots.get("location") and not slots.get("day_number") and not slots.get("destination_to_replace"):
                return "change_location", max(ml_conf, 0.90)
            return "replace_destination", max(ml_conf, 0.90)

    if slots.get("destination_to_add") or slots.get("add_count") or (
        any(w in q for w in ["tambahkan", "tambahin", "masukkan"]) and not (slots.get("delta_days") or "hari" in q)
    ):
        if has_itin:
            return "add_destination", max(ml_conf, 0.90)

    # 2. Itinerary duration extension / shortening
    if slots.get("delta_days") is not None:
        if slots["delta_days"] > 0:
            return "extend_itinerary", max(ml_conf, 0.92)
        return "shorten_itinerary", max(ml_conf, 0.92)

    if has_itin and slots.get("duration_days") is not None and not slots.get("location"):
        new_d = slots["duration_days"]
        if new_d > cur_days:
            return "extend_itinerary", max(ml_conf, 0.92)
        if new_d < cur_days:
            return "shorten_itinerary", max(ml_conf, 0.92)
        return "modify_itinerary", max(ml_conf, 0.88)

    # 3. Day-specific modification (e.g. "hari kedua khusus wisata alam")
    if has_itin and slots.get("day_number") is not None and (slots.get("categories") or "khusus" in q or "ubah" in q):
        return "modify_itinerary", max(ml_conf, 0.90)

    # 4. Budget change
    if slots.get("budget") is not None and (
        has_itin or any(w in q for w in ["budget", "anggaran", "biaya", "uang", "buat ulang"])
    ):
        return "change_budget", max(ml_conf, 0.90)

    # 5. Location change during active session
    if slots.get("location") and state.get("location") and slots["location"] != state["location"]:
        if any(w in q for w in ["pindah", "ganti", "ubah", "ke "]):
            if not (slots.get("duration_days") or fuzzy_any(toks, ITIN_KW, cutoff=0.68)):
                return "change_location", max(ml_conf, 0.88)

    # 6. Mix category (multiple categories or explicit mix request)
    if len(slots.get("categories") or []) >= 2 or any(w in q for w in ["campur", "gabung", "kombinasi", "mix"]):
        if fuzzy_any(toks, ITIN_KW, cutoff=0.68) or slots.get("duration_days") is not None:
            return "create_itinerary", max(ml_conf, 0.90)
        return "mix_category", max(ml_conf, 0.90)

    # 7. Create itinerary
    if fuzzy_any(toks, ITIN_KW, cutoff=0.68) or slots.get("duration_days") is not None:
        return "create_itinerary", max(ml_conf, 0.90)

    # 8. Greeting / thanks / detail / search
    if fuzzy_any(toks, GREET_KW, cutoff=0.78) and not slots.get("location") and not slots.get("categories"):
        return "greeting", max(ml_conf, 0.90)

    if fuzzy_any(toks, THANKS_KW, cutoff=0.78) and not slots.get("location") and not slots.get("categories"):
        return "general_question", max(ml_conf, 0.85)

    if any(w in q for w in ["detail", "info", "informasi", "jam buka", "harga tiket", "alamat", "tentang"]) and not slots.get("categories"):
        return "show_destination_detail", max(ml_conf, 0.85)

    if slots.get("location") and not slots.get("categories"):
        return "search_destination", max(ml_conf, 0.85)

    if slots.get("categories"):
        return "search_category", max(ml_conf, 0.85)

    return ml_intent, ml_conf
