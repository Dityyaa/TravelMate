import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
DATASETS_DIR = os.path.join(OUTPUT_DIR, "datasets")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

DATA_CLEAN_PATH = os.path.join(DATASETS_DIR, "travel_destinations_clean.csv")
INTENTS_16_PATH = os.path.join(DATASETS_DIR, "travel_intents_16.csv")
INTENTS_25_PATH = os.path.join(DATASETS_DIR, "travel_intents_25.csv")
TFIDF_MODEL_PATH = os.path.join(MODELS_DIR, "travelmate_intent_model.joblib")
INDOBERT_LITE_DIR = os.path.join(MODELS_DIR, "indobert_lite_intent_model")
INDOBERT_RESULTS_DIR = os.path.join(OUTPUT_DIR, "results_lite")

# Single-place hyperparameter configuration for indobenchmark/indobert-lite-base-p2
INDOBERT_CONFIG = {
    "model_name": "indobenchmark/indobert-lite-base-p2",
    "max_length": 48,
    "learning_rate": 2e-5,
    "per_device_train_batch_size": 16,
    "per_device_eval_batch_size": 16,
    "num_train_epochs": 10,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "gradient_accumulation_steps": 2,
    "eval_strategy": "epoch",
    "save_strategy": "epoch",
    "load_best_model_at_end": True,
    "metric_for_best_model": "macro_f1",
    "greater_is_better": True,
    "logging_steps": 20,
    "save_total_limit": 2,
    "report_to": "none",
    "seed": 42,
}

INTENT_LABELS = [
    "greeting",
    "search_destination",
    "search_category",
    "recommend_destination",
    "search_trending",
    "show_destination_detail",
    "ask_destination_location",
    "ask_destination_ticket",
    "ask_destination_opening_hours",
    "ask_destination_facilities",
    "ask_destination_activity",
    "ask_destination_tips",
    "ask_destination_access",
    "create_itinerary",
    "modify_itinerary",
    "extend_itinerary",
    "shorten_itinerary",
    "add_destination",
    "remove_destination",
    "replace_destination",
    "set_destination_count",
    "mix_category",
    "change_location",
    "change_budget",
    "general_question",
]

CATEGORY_SYNONYMS = {
    "alam": ["alam", "nature", "nature_reserve", "waterfall", "peak", "park", "hot_spring", "cave_entrance", "viewpoint", "camp_site", "picnic_site"],
    "pantai": ["pantai", "beach"],
    "sejarah": ["sejarah", "historic", "monument", "memorial", "archaeological_site", "castle", "ruins", "fort"],
    "budaya": ["budaya", "culture", "cultural", "museum", "gallery", "artwork", "memorial", "archaeological_site"],
    "museum": ["museum", "gallery"],
    "keluarga": ["keluarga", "rekreasi", "theme_park", "zoo", "aquarium", "park", "picnic_site"],
    "kuliner": ["kuliner", "makanan", "restaurant", "cafe", "food", "warung"],
    "pegunungan": ["pegunungan", "gunung", "peak", "viewpoint", "volcano"],
}

ALL_CATEGORIES = list(CATEGORY_SYNONYMS.keys())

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
    "jabar": "Bandung",
}
