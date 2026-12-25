import json
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "Language Detection",
    "transformer",
    "saved_models",
)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.15):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv_proj(x).view(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if pad_mask is not None:
            scores = scores.masked_fill(~pad_mask[:, None, None, :], float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = (weights @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.15):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x), pad_mask=pad_mask))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class LanguageTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = 258,
        num_classes: int = 57,
        max_len: int = 192,
        d_model: int = 192,
        num_heads: int = 6,
        num_layers: int = 3,
        d_ff: int = 384,
        dropout: float = 0.15,
        patch_stride: int = 2,
    ):
        super().__init__()
        self.pad_id = 0
        self.max_len = max_len
        self.patch_stride = patch_stride
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.patch_stem = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=patch_stride, padding=1),
            nn.GELU(),
        )
        stem_len = (max_len + patch_stride - 1) // patch_stride
        self.pos_emb = nn.Embedding(stem_len, d_model)
        self.register_buffer("pos_ids", torch.arange(stem_len).unsqueeze(0), persistent=False)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.token_emb(input_ids).transpose(1, 2)
        x = self.patch_stem(x).transpose(1, 2)
        Tp = x.size(1)
        pad_mask = input_ids[:, :: self.patch_stride][:, :Tp] != self.pad_id
        x = self.drop(x + self.pos_emb(self.pos_ids[:, :Tp]))
        for block in self.blocks:
            x = block(x, pad_mask=pad_mask)
        x = self.norm(x)
        mask_f = pad_mask.unsqueeze(-1).float()
        pooled = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return self.classifier(pooled)


class LocalLanguageDetector:
    """Loads our locally trained Transformer state_dict cleanly across all PyTorch/Python versions."""

    def __init__(
        self,
        weights_path: str | None = None,
        labels_path: str | None = None,
        device: str | None = None,
    ):
        self.weights_path = weights_path or os.path.join(DEFAULT_MODEL_DIR, "combined_weights.pt")
        self.labels_path = labels_path or os.path.join(DEFAULT_MODEL_DIR, "combined_labels.json")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        with open(self.labels_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.id2label: dict[str, str] = meta["id2label"]
        self.max_len: int = int(meta["max_len"])

        self.model = LanguageTransformer(
            vocab_size=258,
            num_classes=len(self.id2label),
            max_len=self.max_len,
        ).to(self.device)
        state_dict = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def encode_batch(self, texts: list[str]) -> torch.Tensor:
        rows = []
        for t in texts:
            raw = str(t).strip().lower().encode("utf-8", errors="ignore")
            ids = [1] + [b + 2 for b in raw[: self.max_len - 1]]
            ids += [0] * (self.max_len - len(ids))
            rows.append(ids)
        return torch.tensor(rows, dtype=torch.long)

    @torch.no_grad()
    def detect(self, text: str) -> tuple[str, float]:
        return self.detect_batch([text])[0]

    @torch.no_grad()
    def detect_batch(self, texts: list[str], batch_size: int = 128) -> list[tuple[str, float]]:
        if not texts:
            return []
        results: list[tuple[str, float]] = []
        for i in range(0, len(texts), batch_size):
            x = self.encode_batch(texts[i : i + batch_size]).to(self.device)
            probs = torch.softmax(self.model(x), dim=-1)
            confs, idxs = probs.max(dim=-1)
            for conf, idx in zip(confs.tolist(), idxs.tolist()):
                results.append((self.id2label[str(int(idx))], float(conf)))
        return results
