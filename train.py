#!/usr/bin/env python3
"""
BERT Sentiment Classifier — Training Script

Freezes bert-base-uncased and trains a linear classification head on
the IMDB dataset. Model and dataset are both downloaded via ModelScope,
which is accessible from mainland China.

Usage:
    conda run -n torch-env python train.py
    conda run -n torch-env python train.py --config config.yaml
"""

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, random_split
from torch.utils.tensorboard.writer import SummaryWriter
from transformers import BertModel, BertTokenizerFast

# Suppress tokenizer parallelism warning when using DataLoader
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# ─────────────────────────── Utilities ───────────────────────────── #


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device(preference: str = "auto") -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ─────────────────────────── Dataset ─────────────────────────────── #


class IMDBDataset(Dataset):
    """
    Pre-tokenizes the entire corpus at construction time (fast tokenizer,
    ~3 s for 25 k samples). Tensors are created lazily per item to keep
    peak memory low.
    """

    def __init__(self, texts: list, labels: list, tokenizer, max_length: int):
        print(f"  [Tokenize] {len(texts):,} samples (max_length={max_length}) …")
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": torch.tensor(
                self.encodings["input_ids"][idx], dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                self.encodings["attention_mask"][idx], dtype=torch.long
            ),
            "token_type_ids": torch.tensor(
                self.encodings["token_type_ids"][idx], dtype=torch.long
            ),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def load_imdb(cfg: dict, tokenizer, split: str) -> IMDBDataset:
    """Download the IMDB split from HuggingFace and return a tokenized Dataset."""
    from datasets import load_dataset

    dataset_id = cfg["data"]["dataset_id"]
    cache_dir = cfg["data"]["cache_dir"]
    print(f"[Data] Loading '{dataset_id}' split='{split}' …")

    ds = load_dataset(
        dataset_id, split=split, cache_dir=cache_dir, trust_remote_code=True
    )

    texts, labels = [], []
    for item in ds:
        texts.append(item["text"])
        labels.append(int(item["label"]))

    print(
        f"  Loaded {len(texts):,} samples  "
        f"(pos={sum(labels):,}, neg={len(labels)-sum(labels):,})"
    )
    return IMDBDataset(texts, labels, tokenizer, cfg["model"]["max_length"])


# ─────────────────────────── Model ───────────────────────────────── #


class BertSentimentClassifier(nn.Module):
    """
    Frozen BERT encoder + trainable linear classification head.

    Architecture:
        BertModel (frozen)  →  pooler_output (768-d)
        Dropout(p)          →  Linear(768, num_labels)
    """

    def __init__(self, model_dir: str, num_labels: int = 2, dropout: float = 0.1):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_dir)
        for param in self.bert.parameters():
            param.requires_grad = False

        hidden = self.bert.config.hidden_size  # 768 for bert-base
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.no_grad():
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
        pooled = self.dropout(outputs.pooler_output)  # (B, 768)
        return self.classifier(pooled)  # (B, num_labels)


# ─────────────────────────── Evaluation ──────────────────────────── #


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids, attention_mask, token_type_ids)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


# ─────────────────────────── Training ────────────────────────────── #


def train(cfg: dict) -> None:
    set_seed(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "auto"))
    print(f"[Info] Device : {device}")

    # ── Directories ───────────────────────────────────────────────
    Path(cfg["paths"]["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["log_dir"]).mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=cfg["paths"]["log_dir"])

    # ── Download BERT from ModelScope ─────────────────────────────
    from modelscope import snapshot_download

    model_dir = snapshot_download(cfg["model"]["modelscope_id"])
    print(f"[Info] BERT   : {model_dir}")

    # ── Tokenizer & Datasets ──────────────────────────────────────
    tokenizer = BertTokenizerFast.from_pretrained(model_dir)
    train_full = load_imdb(cfg, tokenizer, "train")
    test_dataset = load_imdb(cfg, tokenizer, "test")

    val_size = int(len(train_full) * cfg["training"]["val_split"])
    train_size = len(train_full) - val_size
    train_ds, val_ds = random_split(
        train_full,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(cfg.get("seed", 42)),
    )
    print(
        f"[Data] Split  : train={train_size:,}  val={val_size:,}  test={len(test_dataset):,}"
    )

    bs = cfg["training"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=bs * 2, shuffle=False, num_workers=0)
    test_loader = DataLoader(
        test_dataset, batch_size=bs * 2, shuffle=False, num_workers=0
    )

    # ── Model ─────────────────────────────────────────────────────
    model = BertSentimentClassifier(
        model_dir=model_dir,
        num_labels=cfg["model"]["num_labels"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[Model] Trainable: {n_train:,} / {n_total:,} params")

    # ── Optimizer & Scheduler ─────────────────────────────────────
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["training"]["epochs"])
    criterion = nn.CrossEntropyLoss()

    # ── Training Loop ─────────────────────────────────────────────
    best_val_acc = 0.0
    patience_ctr = 0
    patience = cfg["training"]["early_stopping_patience"]
    grad_clip = cfg["training"].get("grad_clip")

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        model.train()
        ep_loss, correct, total = 0.0, 0, 0
        t0 = time.time()

        for step, batch in enumerate(train_loader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask, token_type_ids)
            loss = criterion(logits, labels)
            loss.backward()

            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()

            ep_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

            if step % 50 == 0:
                print(
                    f"  E{epoch} [{step:>4}/{len(train_loader)}] loss={loss.item():.4f}"
                )

        scheduler.step()

        train_loss = ep_loss / total
        train_acc = correct / total
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:>2}/{cfg['training']['epochs']} │ "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f} │ "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f} │ "
            f"{elapsed:.0f}s"
        )

        writer.add_scalars("Loss", {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalars("Accuracy", {"train": train_acc, "val": val_acc}, epoch)
        writer.add_scalar("LR", scheduler.get_last_lr()[0], epoch)

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_acc": val_acc,
                    "config": cfg,
                    "model_dir": model_dir,
                },
                cfg["paths"]["best_model"],
            )
            print(f"  → Saved best model  (val_acc={val_acc:.4f})")
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(
                    f"[EarlyStopping] No improvement for {patience} epochs. Stopping."
                )
                break

    # ── Final Test Evaluation ─────────────────────────────────────
    print("\n[Test] Evaluating best checkpoint on test set …")
    ckpt = torch.load(
        cfg["paths"]["best_model"], map_location=device, weights_only=False
    )
    model.load_state_dict(ckpt["model_state_dict"])
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"[Test] loss={test_loss:.4f}  acc={test_acc:.4f}")

    writer.close()
    print(f"\n[Done] Best val acc : {best_val_acc:.4f}")
    print(f"[Done] Test acc     : {test_acc:.4f}")
    print(f"[Done] Checkpoint   : {cfg['paths']['best_model']}")
    print("[Done] TensorBoard  : tensorboard --logdir runs/")


# ─────────────────────────── Entry ───────────────────────────────── #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BERT Sentiment Classifier — Training")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(cfg)
