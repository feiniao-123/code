from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer


class TextEncoder:
    def __init__(self, path):
        if not Path(path).is_dir():
            raise ValueError(f"Local text encoder directory is missing: {path}")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).cpu().eval()
        self.model.requires_grad_(False)
        self.cached = lru_cache(maxsize=4096)(self.encode_one)

    @torch.no_grad()
    def encode(self, texts):
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        hidden = self.model(**batch).last_hidden_state.float()
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return torch.nn.functional.normalize(pooled, dim=1)

    def encode_one(self, text):
        return self.encode([text])[0]

    def cosine(self, left, right):
        return float(self.cached(left) @ self.cached(right))
