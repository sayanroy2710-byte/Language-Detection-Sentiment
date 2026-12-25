import json
import os
import torch


DEFAULT_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "Language Detection",
    "transformer",
    "saved_models",
)


class LocalLanguageDetector:
    """Wrapper around our locally trained standalone TorchScript Transformer model."""

    def __init__(
        self,
        model_path: str | None = None,
        labels_path: str | None = None,
        device: str | None = None,
    ):
        self.model_path = model_path or os.path.join(DEFAULT_MODEL_DIR, "combined_model.pt")
        self.labels_path = labels_path or os.path.join(DEFAULT_MODEL_DIR, "combined_labels.json")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.model = torch.jit.load(self.model_path, map_location=self.device)
        self.model.eval()

        with open(self.labels_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.id2label: dict[str, str] = meta["id2label"]
        self.max_len: int = int(meta["max_len"])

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
