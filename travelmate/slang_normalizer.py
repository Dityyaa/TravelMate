import re
import difflib
from typing import Dict, Any, List, Tuple

NEGATION_WORDS = {"tidak", "nggak", "ngga", "gak", "ga", "enggak", "jangan", "bukan", "belum", "tanpa"}

# Slang & abbreviation dictionary (context-safe, preserves negations)
SLANG_ABBREV_MAP = {
    "yg": "yang",
    "dgn": "dengan",
    "dg": "dengan",
    "utk": "untuk",
    "buat": "untuk",
    "bwt": "untuk",
    "brp": "berapa",
    "brapa": "berapa",
    "gmn": "bagaimana",
    "gmna": "bagaimana",
    "gimana": "bagaimana",
    "dmna": "di mana",
    "dmn": "di mana",
    "dimana": "di mana",
    "kmn": "ke mana",
    "kmna": "ke mana",
    "rekomen": "rekomendasi",
    "rekomendasiin": "rekomendasikan",
    "rekomendasin": "rekomendasikan",
    "skrg": "sekarang",
    "skg": "sekarang",
    "aja": "saja",
    "aj": "saja",
    "doang": "saja",
    "bgt": "banget",
    "bngt": "banget",
    "bgd": "banget",
    "rame": "ramai",
    "sepi": "tenang",
    "kuy": "ayo",
    "yuk": "ayo",
    "bro": "",
    "sis": "",
    "min": "",
    "dong": "",
    "nih": "",
    "sih": "",
    "deh": "",
    "kah": "",
    "yaa": "ya",
    "plis": "tolong",
    "pls": "tolong",
    "tiketnya": "harga tiket",
    "htm": "harga tiket masuk",
    "bukanya": "jam buka",
    "tutupnya": "jam tutup",
    "ngadem": "wisata alam sejuk",
    "healing": "wisata alam relaksasi",
    "staycation": "liburan santai",
    "foto": "spot foto",
    "instagramable": "bagus untuk foto",
    "worth it": "layak dikunjungi",
    "hidden gem": "destinasi tersembunyi",
    "lagi hits": "sedang populer",
    "lagi viral": "sedang viral",
    "naik daun": "sedang populer",
    "murmer": "murah meriah",
    "low budget": "hemat",
    "weekend": "akhir pekan",
    "weekday": "hari kerja",
    "infonya": "informasi",
    "dtg": "datang",
    "ksn": "ke sana",
    "ksana": "ke sana",
    "mksd": "maksud",
    "mksh": "terima kasih",
    "makasih": "terima kasih",
    "thx": "terima kasih",
    "tq": "terima kasih",
}

TYPO_CORRECTION_VOCAB = [
    "wisata", "rekomendasi", "itinerary", "destinasi", "pegunungan", "gunung",
    "pantai", "sejarah", "budaya", "kuliner", "keluarga", "museum", "alam",
    "bandung", "jakarta", "yogyakarta", "bali", "lombok", "medan", "makassar",
    "surabaya", "malang", "semarang", "manado", "palembang", "padang",
    "tiket", "lokasi", "alamat", "fasilitas", "aktivitas", "tips", "akses",
    "tambahkan", "kurangi", "perpanjang", "ganti", "hapus", "campurkan",
]


def _context_aware_ga(tokens: List[str], idx: int) -> str:
    """
    'ga' / 'gak' can mean negation ('tidak') or question particle ('tidak' at end, e.g. 'ada yg adem ga?').
    Preserve negation semantics explicitly!
    """
    tok = tokens[idx]
    if tok in ("nggak", "ngga", "enggak", "gak", "gk"):
        return "tidak"
    if tok == "ga":
        # End of sentence ("ada wisata yg adem ga?") -> keep as question/negation marker "tidak"
        return "tidak"
    return tok


def normalize_slang(text: str) -> Dict[str, Any]:
    """
    Normalize Indonesian slang, abbreviations, mixed ID-EN phrases, and simple typos
    while preserving negations and storing original + normalized text for evaluation.
    """
    original = str(text or "").strip()
    lowered = re.sub(r"\s+", " ", original.lower()).strip()

    # Keep punctuation separated cleanly for phrase replacement
    phrase_text = lowered
    replacements: List[Tuple[str, str]] = []

    # Multi-word slang phrases first
    for phrase in ("worth it", "hidden gem", "lagi hits", "lagi viral", "naik daun", "low budget"):
        if phrase in phrase_text:
            rep = SLANG_ABBREV_MAP[phrase]
            phrase_text = phrase_text.replace(phrase, rep)
            replacements.append((phrase, rep))

    raw_tokens = re.findall(r"\d+(?:[.,]\d+)*|[a-z]+|[?!.,]", phrase_text)
    out_tokens: List[str] = []
    has_negation = False

    for i, tok in enumerate(raw_tokens):
        if tok in ("?", "!", ".", ","):
            continue
        if tok in NEGATION_WORDS or tok in ("gk",):
            has_negation = True
            norm_tok = _context_aware_ga(raw_tokens, i) if tok in ("ga", "gak", "gk", "nggak", "ngga", "enggak") else tok
            if norm_tok != tok:
                replacements.append((tok, norm_tok))
            out_tokens.append(norm_tok)
            continue

        if tok in SLANG_ABBREV_MAP:
            rep = SLANG_ABBREV_MAP[tok]
            if rep != tok:
                replacements.append((tok, rep))
            if rep:
                out_tokens.extend(rep.split())
            continue

        # Light typo correction on alphabetic tokens >= 5 chars
        if tok.isalpha() and len(tok) >= 5:
            matches = difflib.get_close_matches(tok, TYPO_CORRECTION_VOCAB, n=1, cutoff=0.82)
            if matches and matches[0] != tok:
                replacements.append((tok, matches[0]))
                out_tokens.append(matches[0])
                continue

        out_tokens.append(tok)

    normalized_text = re.sub(r"\s+", " ", " ".join(out_tokens)).strip()

    # Infer high-level user preferences from slang/informal cues
    inferred_prefs: List[str] = []
    if any(w in lowered for w in ["adem", "ngadem", "sejuk", "dingin"]):
        inferred_prefs.append("sejuk")
    if "healing" in lowered or "santai" in lowered or "tenang" in lowered:
        inferred_prefs.append("relaksasi")
    if any(p in lowered for p in ["tidak terlalu rame", "nggak terlalu rame", "ga terlalu rame", "gak rame", "nggak rame", "sepi"]):
        inferred_prefs.append("tidak_ramai")
    if "worth it" in lowered:
        inferred_prefs.append("worth_it")
    if "hidden gem" in lowered:
        inferred_prefs.append("hidden_gem")
    if any(w in lowered for w in ["foto", "instagramable", "estetik"]):
        inferred_prefs.append("spot_foto")

    return {
        "original_text": original,
        "normalized_text": normalized_text or lowered,
        "slang_replacements": replacements,
        "has_negation": has_negation,
        "preferences_inferred": inferred_prefs,
    }
