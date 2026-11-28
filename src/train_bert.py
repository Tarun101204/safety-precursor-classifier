import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.train_baseline import (
    TARGET_RECALL,
    build_curve_points,
    evaluate_at_threshold,
    evaluate_top_k_budgets,
    select_high_recall_threshold,
)


PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("outputs/reports")


class TextLabelDataset(Dataset):
    def __init__(self, texts: List[str], labels: np.ndarray):
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Tuple[str, int]:
        return self.texts[idx], int(self.labels[idx])


def make_collate_fn(tokenizer: Any, max_len: int):
    def collate(batch: List[Tuple[str, int]]) -> Dict[str, torch.Tensor]:
        texts, labels = zip(*batch)
        enc = tokenizer(
            list(texts),
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc

    return collate


def predict_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    probs: List[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            batch_probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            probs.append(batch_probs)
    return np.concatenate(probs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT/BERT for SIF precursor screening.")
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--mode", choices=["raw", "precursor"], default="precursor")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-train-samples", type=int, default=50000)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[bert] Device={device} | model={args.model_name} | mode={args.mode}")

    text_col = "NARRATIVE" if args.mode == "raw" else "NARRATIVE_MASKED"
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv").fillna("")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv").fillna("")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv").fillna("")

    if args.max_train_samples > 0 and len(train_df) > args.max_train_samples:
        pos = train_df[train_df["label"] == 1]
        neg = train_df[train_df["label"] == 0].sample(
            n=max(1, args.max_train_samples - len(pos)),
            random_state=42,
        )
        train_df = pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=42)
    print(f"[bert] Train rows={len(train_df):,} (positives={int(train_df['label'].sum()):,})")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2).to(device)

    y_train = train_df["label"].values
    n_pos = max(1, int(y_train.sum()))
    n_neg = max(1, len(y_train) - n_pos)
    weights = torch.tensor([1.0, n_neg / n_pos], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    collate_fn = make_collate_fn(tokenizer, args.max_len)

    train_loader = DataLoader(
        TextLabelDataset(train_df[text_col].astype(str).tolist(), y_train),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        TextLabelDataset(val_df[text_col].astype(str).tolist(), val_df["label"].values),
        batch_size=args.batch_size * 2,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        TextLabelDataset(test_df[text_col].astype(str).tolist(), test_df["label"].values),
        batch_size=args.batch_size * 2,
        collate_fn=collate_fn,
    )

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())
            if step % 200 == 0 or step == len(train_loader):
                print(
                    f"[bert] Epoch {epoch}/{args.epochs} step {step}/{len(train_loader)} "
                    f"avg_loss={total_loss / step:.4f} elapsed={time.time() - t0:.1f}s"
                )

    print("[bert] Scoring validation and test splits...")
    val_probs = predict_probs(model, val_loader, device)
    test_probs = predict_probs(model, test_loader, device)
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    tuned_threshold, val_stats = select_high_recall_threshold(y_val, val_probs)
    track_metrics = {
        "track": args.mode,
        "text_column": text_col,
        "pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "val_selection": val_stats,
        "default_threshold_0_50": evaluate_at_threshold(y_test, test_probs, 0.50),
        "tuned_high_recall": evaluate_at_threshold(y_test, test_probs, tuned_threshold),
        "top_k_budgets": evaluate_top_k_budgets(y_test, test_probs),
        "pr_curve_points": build_curve_points(y_test, test_probs),
    }

    payload = {
        "model_family": args.model_name,
        "target_recall_floor": TARGET_RECALL,
        "train_samples_used": len(train_df),
        "dataset": {
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "test_sif_count": int(y_test.sum()),
            "test_prevalence": round(float(y_test.mean()), 5),
        },
        "tracks": {args.mode: track_metrics},
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    save_dir = MODELS_DIR / f"bert_{args.mode}"
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    with open(REPORTS_DIR / "bert_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    d = track_metrics["default_threshold_0_50"]
    t = track_metrics["tuned_high_recall"]
    print(
        f"[bert:{args.mode}] PR-AUC={track_metrics['pr_auc']:.4f} | ROC-AUC={track_metrics['roc_auc']:.4f}\n"
        f"  Default @0.50   -> P={d['precision']:.4f}, R={d['recall']:.4f}, F1={d['f1']:.4f}\n"
        f"  Tuned   @{t['threshold']:.4f} -> P={t['precision']:.4f}, R={t['recall']:.4f}, AlertRate={t['alert_rate']*100:.1f}%"
    )


if __name__ == "__main__":
    main()
