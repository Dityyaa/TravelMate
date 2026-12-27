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
    INTENTS_16_PATH,
    TFIDF_MODEL_PATH,
    INDOBERT_LITE_DIR,
    INDOBERT_RESULTS_DIR,
    INDOBERT_CONFIG,
)

for d in (DATASETS_DIR, MODELS_DIR, PLOTS_DIR, INDOBERT_LITE_DIR, INDOBERT_RESULTS_DIR):
    os.makedirs(d, exist_ok=True)


def build_16_intent_dataset() -> pd.DataFrame:
    cities = [
        "Jakarta", "Bandung", "Yogyakarta", "Surabaya", "Bali", "Lombok",
        "Medan", "Padang", "Palembang", "Semarang", "Malang", "Makassar",
    ]
    categories = ["alam", "pantai", "sejarah", "kuliner", "keluarga", "museum", "budaya"]
    places = ["Kawah Putih", "Borobudur", "Raja Ampat", "Danau Toba", "Tanah Lot", "Gunung Karang"]
    days_list = [1, 2, 3, 4]
    budgets = ["Rp300.000", "Rp500.000", "1 juta", "500rb"]

    rows = []

    def add(intent, text):
        rows.append({"text": text, "intent": intent})

    for c in cities:
        add("search_destination", f"carikan tempat wisata di {c}")
        add("search_destination", f"tempat wisata apa saja di {c}")
        add("search_destination", f"cari objek wisata {c}")
        add("recommend_destination", f"rekomendasi wisata terbaik di {c}")
        add("recommend_destination", f"kasih saran destinasi seru di {c}")
        add("recommend_destination", f"tempat populer yang wajib dikunjungi di {c}")
        add("change_location", f"pindah tujuan ke {c}")
        add("change_location", f"ganti kotanya jadi {c}")
        add("change_location", f"ubah lokasi ke {c}")
        for d in days_list:
            add("create_itinerary", f"buatkan itinerary {d} hari di {c}")
            add("create_itinerary", f"susun jadwal liburan {d} hari ke {c}")
        for cat in categories:
            add("search_category", f"carikan wisata {cat} di {c}")
            add("search_category", f"rekomendasi tempat {cat} sekitar {c}")

    for i, c1 in enumerate(categories):
        c2 = categories[(i + 1) % len(categories)]
        c3 = categories[(i + 2) % len(categories)]
        add("mix_category", f"wisata {c1} dan {c2}")
        add("mix_category", f"gabungkan wisata {c1}, {c2}, dan {c3}")
        add("mix_category", f"kombinasi {c1} dan {c2} di Bandung")
    add("mix_category", "campurkan semua kategori wisata")

    for d in [1, 2, 3]:
        add("extend_itinerary", f"tambah {d} hari lagi")
        add("extend_itinerary", f"perpanjang itinerary jadi {d + 2} hari")
        add("extend_itinerary", f"ubah menjadi {d + 2} hari")
        add("shorten_itinerary", f"kurangi menjadi {d} hari")
        add("shorten_itinerary", f"persingkat jadi {d} hari")
        add("shorten_itinerary", f"kurangi {d} hari")

    for cat in categories:
        add("modify_itinerary", f"hari kedua khusus wisata {cat}")
        add("modify_itinerary", f"ubah hari pertama jadi wisata {cat}")
        add("modify_itinerary", f"hari ke 2 fokus {cat} saja")
        add("add_destination", f"tambahkan wisata {cat} di hari pertama")
        add("add_destination", f"tambahin destinasi {cat} lagi")
    for n in [1, 2, 3]:
        add("add_destination", f"tambahkan {n} tempat lagi")
        add("add_destination", "pertahankan tempat yang sudah ada tetapi tambahkan destinasi lain")

    for p in places:
        add("remove_destination", f"hapus {p}")
        add("remove_destination", f"buang {p} dari itinerary")
        add("remove_destination", f"hilangkan {p}")
        add("replace_destination", f"ganti {p} dengan tempat lain")
        add("replace_destination", f"tidak cocok dengan {p}")
        add("show_destination_detail", f"jelaskan tentang {p}")
        add("show_destination_detail", f"informasi lengkap dan jam buka {p}")
        add("show_destination_detail", f"berapa harga tiket masuk {p}")

    add("replace_destination", "ganti destinasi terakhir dengan wisata sejarah")
    add("replace_destination", "saya tidak cocok dengan hari ke 2")
    add("replace_destination", "ganti rekomendasi yang lain")
    add("replace_destination", "cari tempat lain yang belum ditampilkan")

    for b in budgets:
        add("change_budget", f"buat ulang dengan budget {b}")
        add("change_budget", f"ubah budget menjadi {b}")
        add("change_budget", f"anggaran saya hanya {b}")
        add("change_budget", f"sesuaikan dengan biaya {b}")

    for g in [
        "halo", "hai", "selamat pagi", "selamat siang", "permisi", "hallo travelmate", "pagi min",
        "halo travelmate", "selamat sore", "selamat malam", "hei", "assalamualaikum", "halo min", "hai asisten",
    ]:
        add("greeting", g)

    for q in [
        "apa yang bisa kamu lakukan", "fitur apa saja yang tersedia",
        "bagaimana cara menggunakan travelmate", "terima kasih banyak",
        "makasih atas bantuannya", "tolong bantu saya merencanakan liburan",
        "apakah rute ini sudah optimal", "siapa kamu", "bisa bantu apa saja",
        "terima kasih", "makasih ya", "oke makasih", "cara pakai aplikasi ini gimana", "bisa buat itinerary ya",
    ]:
        add("general_question", q)

    df = pd.DataFrame(rows).drop_duplicates().reset_index(drop=True)
    df.to_csv(INTENTS_16_PATH, index=False, encoding="utf-8-sig")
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
    plt.figure(figsize=(12, 9))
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
    df = build_16_intent_dataset()
    print(f"Dataset 16-intent dibuat: {len(df)} baris, {df['intent'].nunique()} intent")

    X = df["text"].astype(str)
    y = df["intent"].astype(str)
    labels = sorted(y.unique())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=INDOBERT_CONFIG["seed"], stratify=y
    )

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
        "Confusion Matrix — TF-IDF + Logistic Regression (16 Intent)",
        os.path.join(PLOTS_DIR, "confusion_matrix_tfidf_16.png"),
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
    y_pred_ib = [id2label[int(i)] for i in np.argmax(pred_out.predictions, axis=-1)]
    p_ib, r_ib, f1_ib, _ = precision_recall_fscore_support(y_test, y_pred_ib, average="macro", zero_division=0)
    acc_ib = accuracy_score(y_test, y_pred_ib)

    print(f"\n[IndoBERT-lite-base-p2] Accuracy={acc_ib:.4f}, Precision={p_ib:.4f}, Recall={r_ib:.4f}, Macro-F1={f1_ib:.4f}")
    print(classification_report(y_test, y_pred_ib, zero_division=0))

    plot_cm(
        y_test, y_pred_ib, labels,
        "Confusion Matrix — indobenchmark/indobert-lite-base-p2 (16 Intent)",
        os.path.join(PLOTS_DIR, "confusion_matrix_indobert_lite.png"),
        cmap="Greens",
    )

    trainer.save_model(INDOBERT_LITE_DIR)
    tokenizer.save_pretrained(INDOBERT_LITE_DIR)

    report = {
        "dataset_rows": len(df),
        "num_intents": len(labels),
        "test_size": len(y_test),
        "tfidf_baseline": {"accuracy": round(acc_tf, 4), "precision": round(p_tf, 4), "recall": round(r_tf, 4), "macro_f1": round(f1_tf, 4)},
        "indobert_lite_base_p2": {"accuracy": round(acc_ib, 4), "precision": round(p_ib, 4), "recall": round(r_ib, 4), "macro_f1": round(f1_ib, 4)},
        "hyperparameters": cfg,
    }
    report_path = os.path.join(OUTPUT_DIR, "model_comparison_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("Report tersimpan di:", report_path)


if __name__ == "__main__":
    main()
