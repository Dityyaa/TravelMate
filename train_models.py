import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from transformers import (
    BertTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

from travelmate.config import (
    DATASETS_DIR,
    MODELS_DIR,
    PLOTS_DIR,
    OUTPUT_DIR,
    INTENTS_25_PATH,
    TFIDF_MODEL_PATH,
    INDOBERT_LITE_DIR,
    INDOBERT_RESULTS_DIR,
    INDOBERT_CONFIG,
)
from travelmate.slang_normalizer import normalize_slang

for d in (DATASETS_DIR, MODELS_DIR, PLOTS_DIR, INDOBERT_LITE_DIR, INDOBERT_RESULTS_DIR):
    os.makedirs(d, exist_ok=True)


def build_25_intent_dataset() -> pd.DataFrame:
    cities = [
        "Jakarta", "Bandung", "Yogyakarta", "Surabaya", "Bali", "Lombok",
        "Medan", "Padang", "Palembang", "Semarang", "Malang", "Makassar",
    ]
    categories = ["alam", "pantai", "sejarah", "kuliner", "keluarga", "museum", "budaya"]
    places = ["Kawah Putih", "Borobudur", "Tanah Lot", "Gunung Tangkuban Perahu", "Danau Toba", "Raja Ampat"]
    days_list = [1, 2, 3, 4]
    budgets = ["Rp300.000", "Rp500.000", "1 juta", "500rb"]

    rows = []

    def add(intent, text, style="formal"):
        rows.append({"text": text, "intent": intent, "style": style})

    for c in cities:
        add("search_destination", f"carikan tempat wisata di {c}", "formal")
        add("search_destination", f"tempat wisata apa saja di {c}", "formal")
        add("search_destination", f"cari wisata di {c} dong", "informal")
        add("recommend_destination", f"rekomendasi wisata terbaik di {c}", "formal")
        add("recommend_destination", f"rekomen tempat healing di {c} dong", "informal")
        add("recommend_destination", f"ada wisata yg adem di {c} ga", "informal")
        add("recommend_destination", f"tempat ngadem di {c} di mana", "informal")
        add("recommend_destination", f"wisata yg worth it buat weekend di {c}", "informal")
        add("recommend_destination", f"yang nggak terlalu rame di {c} ada", "informal")
        add("search_trending", f"tempat yang lagi hits di {c}", "informal")
        add("search_trending", f"wisata yang lagi viral di tiktok sekitar {c}", "informal")
        add("search_trending", f"hidden gem di {c} apa saja", "informal")
        add("search_trending", f"destinasi populer yang sedang naik daun di {c}", "formal")
        add("change_location", f"pindah tujuan ke {c}", "formal")
        add("change_location", f"ganti kotanya jadi {c}", "informal")
        for d in days_list:
            add("create_itinerary", f"buatkan itinerary {d} hari di {c}", "formal")
            add("create_itinerary", f"buatin jadwal liburan {d} hari ke {c} dong", "informal")
        for cat in categories:
            add("search_category", f"carikan wisata {cat} di {c}", "formal")
            add("search_category", f"rekomen tempat {cat} di {c}", "informal")

    for i, c1 in enumerate(categories):
        c2 = categories[(i + 1) % len(categories)]
        c3 = categories[(i + 2) % len(categories)]
        add("mix_category", f"wisata {c1} dan {c2}", "formal")
        add("mix_category", f"gabungkan wisata {c1}, {c2}, dan {c3}", "formal")
        add("mix_category", f"campur {c1} sm {c2} aja", "informal")
    add("mix_category", "campurkan semua kategori wisata", "formal")

    for d in [1, 2, 3]:
        add("extend_itinerary", f"tambah {d} hari lagi", "formal")
        add("extend_itinerary", f"perpanjang itinerary jadi {d + 2} hari", "formal")
        add("extend_itinerary", f"tambahin {d} hari dong", "informal")
        add("shorten_itinerary", f"kurangi menjadi {d} hari", "formal")
        add("shorten_itinerary", f"persingkat jadi {d} hari aja", "informal")

    for cat in categories:
        add("modify_itinerary", f"hari kedua khusus wisata {cat}", "formal")
        add("modify_itinerary", f"ubah hari pertama jadi wisata {cat}", "formal")
        add("add_destination", f"tambahkan wisata {cat} di hari pertama", "formal")
        add("add_destination", f"tambahin tempat {cat} lagi", "informal")
    for n in [1, 2, 3]:
        add("add_destination", f"tambahkan {n} tempat lagi", "formal")
        add("set_destination_count", f"hari 1 cukup {n} tempat saja", "formal")
        add("set_destination_count", f"jadikan hari 1 hanya {n} gunung saja", "formal")
        add("set_destination_count", f"cukup {n} destinasi saja", "informal")
        add("set_destination_count", f"maksimal {n} tempat aja", "informal")

    for p in places:
        add("remove_destination", f"hapus {p}", "formal")
        add("remove_destination", f"buang {p} dari itinerary", "informal")
        add("replace_destination", f"ganti {p} dengan tempat lain", "formal")
        add("replace_destination", f"tidak cocok dengan {p}", "formal")
        add("show_destination_detail", f"informasi wisata {p}", "formal")
        add("show_destination_detail", f"ceritakan tentang {p}", "formal")
        add("show_destination_detail", f"gmn kalau ke {p}", "informal")
        add("ask_destination_location", f"{p} ada di mana", "formal")
        add("ask_destination_location", f"lokasi {p} dmn ya", "informal")
        add("ask_destination_ticket", f"berapa harga tiket masuk {p}", "formal")
        add("ask_destination_ticket", f"tiketnya {p} brp", "informal")
        add("ask_destination_opening_hours", f"jam buka {p} sampai kapan", "formal")
        add("ask_destination_opening_hours", f"bukanya {p} jam brp", "informal")
        add("ask_destination_facilities", f"apa saja fasilitas di {p}", "formal")
        add("ask_destination_facilities", f"{p} cocok untuk keluarga ga", "informal")
        add("ask_destination_activity", f"apa daya tarik {p}", "formal")
        add("ask_destination_activity", f"di {p} bisa ngapain aja", "informal")
        add("ask_destination_tips", f"tips berkunjung ke {p}", "formal")
        add("ask_destination_tips", f"saran kalau mau ke {p}", "informal")
        add("ask_destination_access", f"bagaimana cara menuju ke {p}", "formal")
        add("ask_destination_access", f"akses ke {p} gmn", "informal")

    for b in budgets:
        add("change_budget", f"buat ulang dengan budget {b}", "formal")
        add("change_budget", f"ubah budget menjadi {b}", "formal")
        add("change_budget", f"budgetnya {b} aja ya", "informal")

    for g, st_type in [
        ("halo", "formal"), ("hai", "formal"), ("selamat pagi", "formal"), ("selamat siang", "formal"),
        ("permisi", "formal"), ("halo travelmate", "formal"), ("bro", "informal"), ("halo min", "informal"),
        ("pagi min", "informal"), ("kuy min", "informal"),
    ]:
        add("greeting", g, st_type)

    for q, st_type in [
        ("apa yang bisa kamu lakukan", "formal"), ("fitur apa saja yang tersedia", "formal"),
        ("bagaimana cara menggunakan travelmate", "formal"), ("terima kasih banyak", "formal"),
        ("makasih atas bantuannya", "informal"), ("oke makasih bro", "informal"),
        ("siapa kamu", "formal"), ("bisa bantu apa saja", "formal"),
    ]:
        add("general_question", q, st_type)

    df = pd.DataFrame(rows).drop_duplicates(subset=["text", "intent"]).reset_index(drop=True)
    df["normalized_text"] = df["text"].apply(lambda t: normalize_slang(t)["normalized_text"])
    df.to_csv(INTENTS_25_PATH, index=False, encoding="utf-8-sig")
    return df


class IntentDataset(Dataset):
    def __init__(self, texts, targets, tokenizer, label2id, max_length=48):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor([label2id[t] for t in targets], dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def plot_cm(y_true, y_pred, labels, title, out_path, cmap="Blues"):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(14, 11))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap=cmap)
    plt.xlabel("Prediksi")
    plt.ylabel("Aktual")
    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    df = build_25_intent_dataset()
    print(f"Dataset 25-intent dibuat: {len(df)} baris, {df['intent'].nunique()} intent")
    print("Distribusi gaya bahasa:\n", df["style"].value_counts())

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=INDOBERT_CONFIG["seed"], stratify=df["intent"]
    )
    X_train = train_df["normalized_text"].astype(str)
    y_train = train_df["intent"].astype(str)
    X_test = test_df["normalized_text"].astype(str)
    y_test = test_df["intent"].astype(str)
    labels = sorted(df["intent"].unique())

    # 1. Baseline: TF-IDF + Logistic Regression
    tfidf_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), strip_accents="unicode", sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=INDOBERT_CONFIG["seed"])),
    ])
    tfidf_pipe.fit(X_train, y_train)
    y_pred_tfidf = tfidf_pipe.predict(X_test)
    p_tf, r_tf, f1_tf, _ = precision_recall_fscore_support(y_test, y_pred_tfidf, average="macro", zero_division=0)
    acc_tf = accuracy_score(y_test, y_pred_tfidf)
    joblib.dump(tfidf_pipe, TFIDF_MODEL_PATH)
    plot_cm(
        y_test, y_pred_tfidf, labels,
        "Confusion Matrix — TF-IDF + Logistic Regression (25 Intent)",
        os.path.join(PLOTS_DIR, "confusion_matrix_tfidf_25.png"),
        cmap="Blues",
    )
    print(f"\n[Baseline TF-IDF] Accuracy={acc_tf:.4f}, Precision={p_tf:.4f}, Recall={r_tf:.4f}, Macro-F1={f1_tf:.4f}")

    # 2. Transformer: indobenchmark/indobert-lite-base-p2
    cfg = INDOBERT_CONFIG
    label2id = {lbl: i for i, lbl in enumerate(labels)}
    id2label = {i: lbl for i, lbl in enumerate(labels)}

    tokenizer = BertTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"],
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    train_ds = IntentDataset(X_train, y_train, tokenizer, label2id, max_length=cfg["max_length"])
    test_ds = IntentDataset(X_test, y_test, tokenizer, label2id, max_length=cfg["max_length"])

    def compute_metrics(eval_pred):
        logits, y_true = eval_pred
        y_pred = np.argmax(logits, axis=-1)
        prec, rec, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": prec,
            "recall": rec,
            "macro_f1": macro_f1,
        }

    training_args = TrainingArguments(
        output_dir=INDOBERT_RESULTS_DIR,
        learning_rate=cfg["learning_rate"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
        num_train_epochs=cfg["num_train_epochs"],
        weight_decay=cfg["weight_decay"],
        warmup_ratio=cfg["warmup_ratio"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        eval_strategy=cfg["eval_strategy"],
        save_strategy=cfg["save_strategy"],
        load_best_model_at_end=cfg["load_best_model_at_end"],
        metric_for_best_model=cfg["metric_for_best_model"],
        greater_is_better=cfg["greater_is_better"],
        logging_steps=cfg["logging_steps"],
        save_total_limit=cfg["save_total_limit"],
        report_to=cfg["report_to"],
        seed=cfg["seed"],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    pred_out = trainer.predict(test_ds)
    y_pred_ib = np.array([id2label[int(i)] for i in np.argmax(pred_out.predictions, axis=-1)])
    p_ib, r_ib, f1_ib, _ = precision_recall_fscore_support(y_test, y_pred_ib, average="macro", zero_division=0)
    acc_ib = accuracy_score(y_test, y_pred_ib)

    # Separate evaluation on Formal vs Informal/Slang subsets
    formal_mask = (test_df["style"] == "formal").values
    informal_mask = (test_df["style"] == "informal").values
    acc_ib_formal = accuracy_score(y_test.values[formal_mask], y_pred_ib[formal_mask]) if formal_mask.any() else 0.0
    acc_ib_informal = accuracy_score(y_test.values[informal_mask], y_pred_ib[informal_mask]) if informal_mask.any() else 0.0
    acc_tf_formal = accuracy_score(y_test.values[formal_mask], np.array(y_pred_tfidf)[formal_mask]) if formal_mask.any() else 0.0
    acc_tf_informal = accuracy_score(y_test.values[informal_mask], np.array(y_pred_tfidf)[informal_mask]) if informal_mask.any() else 0.0

    print(f"\n[IndoBERT-lite-base-p2] Accuracy={acc_ib:.4f}, Precision={p_ib:.4f}, Recall={r_ib:.4f}, Macro-F1={f1_ib:.4f}")
    print(f"  -> Formal Accuracy: {acc_ib_formal:.4f} | Informal/Slang Accuracy: {acc_ib_informal:.4f}")
    print(classification_report(y_test, y_pred_ib, zero_division=0))

    plot_cm(
        y_test, y_pred_ib, labels,
        "Confusion Matrix — indobenchmark/indobert-lite-base-p2 (25 Intent)",
        os.path.join(PLOTS_DIR, "confusion_matrix_indobert_lite.png"),
        cmap="Greens",
    )

    trainer.save_model(INDOBERT_LITE_DIR)
    tokenizer.save_pretrained(INDOBERT_LITE_DIR)

    report = {
        "dataset_rows": len(df),
        "num_intents": len(labels),
        "test_size": len(y_test),
        "tfidf_baseline": {
            "accuracy": round(acc_tf, 4),
            "precision": round(p_tf, 4),
            "recall": round(r_tf, 4),
            "macro_f1": round(f1_tf, 4),
            "formal_accuracy": round(acc_tf_formal, 4),
            "informal_slang_accuracy": round(acc_tf_informal, 4),
        },
        "indobert_lite_base_p2": {
            "accuracy": round(acc_ib, 4),
            "precision": round(p_ib, 4),
            "recall": round(r_ib, 4),
            "macro_f1": round(f1_ib, 4),
            "formal_accuracy": round(acc_ib_formal, 4),
            "informal_slang_accuracy": round(acc_ib_informal, 4),
        },
        "hyperparameters": cfg,
    }
    report_path = os.path.join(OUTPUT_DIR, "model_comparison_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("Report tersimpan di:", report_path)


if __name__ == "__main__":
    main()
