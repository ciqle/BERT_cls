#!/usr/bin/env python3
"""
BERT Sentiment Classifier — Inference Script

Loads a trained checkpoint and predicts positive/negative sentiment.

Usage:
    # Single review
    conda run -n torch-env python inference.py --text "This movie was absolutely fantastic!"

    # Batch from file (one review per line)
    conda run -n torch-env python inference.py --file reviews.txt

    # Custom checkpoint
    conda run -n torch-env python inference.py --checkpoint checkpoints/best_model.pt --text "..."
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, BertTokenizerFast

# ─────────────────────────── Model ───────────────────────────────── #


class BertSentimentClassifier(nn.Module):
    """Must match the architecture used in train.py."""

    def __init__(self, model_dir: str, num_labels: int = 2, dropout: float = 0.1):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_dir)
        for param in self.bert.parameters():
            param.requires_grad = False
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        with torch.no_grad():
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
        pooled = self.dropout(outputs.pooler_output)
        return self.classifier(pooled)


# ─────────────────────────── Helpers ─────────────────────────────── #


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(checkpoint_path: str):
    """Load model, tokenizer and config from a saved checkpoint."""
    device = get_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    cfg = ckpt["config"]
    model_dir = ckpt["model_dir"]

    model = BertSentimentClassifier(
        model_dir=model_dir,
        num_labels=cfg["model"]["num_labels"],
        dropout=cfg["model"]["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tokenizer = BertTokenizerFast.from_pretrained(model_dir)
    return model, tokenizer, cfg, device


@torch.no_grad()
def predict(
    texts: list[str],
    model: nn.Module,
    tokenizer,
    cfg: dict,
    device: torch.device,
) -> list[dict]:
    """Return per-text predictions with probabilities."""
    max_length = cfg["model"]["max_length"]

    encoding = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)
    token_type_ids = encoding["token_type_ids"].to(device)

    logits = model(input_ids, attention_mask, token_type_ids)
    probs = F.softmax(logits, dim=-1)  # (N, 2)

    results = []
    for i, text in enumerate(texts):
        neg_prob = probs[i, 0].item()
        pos_prob = probs[i, 1].item()
        results.append(
            {
                "text": text[:100] + ("…" if len(text) > 100 else ""),
                "label": "POSITIVE" if pos_prob >= 0.5 else "NEGATIVE",
                "positive": pos_prob,
                "negative": neg_prob,
            }
        )
    return results


def print_results(results: list[dict]) -> None:
    sep = "─" * 64
    print(f"\n{sep}")
    for r in results:
        print(f"Text     : {r['text']}")
        print(f"Label    : {r['label']}")
        print(f"Positive : {r['positive']:.4f}   Negative : {r['negative']:.4f}")
        print(sep)


# ─────────────────────────── Entry ───────────────────────────────── #


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BERT Sentiment Classifier — Inference"
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/best_model.pt",
        help="Path to saved checkpoint (default: checkpoints/best_model.pt)",
    )
    parser.add_argument(
        "--text", type=str, default=None, help="Single review text to classify"
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to a text file with one review per line",
    )
    args = parser.parse_args()

    if args.text is None and args.file is None:
        parser.print_help()
        sys.exit(0)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"[Error] Checkpoint not found: {checkpoint_path}", file=sys.stderr)
        print("  Train first:  python train.py --config config.yaml", file=sys.stderr)
        sys.exit(1)

    print(f"[Info] Loading checkpoint: {checkpoint_path}")
    model, tokenizer, cfg, device = load_model(str(checkpoint_path))
    print(f"[Info] Device: {device}")

    if args.text:
        texts = [args.text]
    else:
        raw = Path(args.file).read_text(encoding="utf-8")
        texts = [line.strip() for line in raw.splitlines() if line.strip()]

    results = predict(texts, model, tokenizer, cfg, device)
    print_results(results)


if __name__ == "__main__":
    main()
