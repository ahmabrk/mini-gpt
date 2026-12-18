import json
from pathlib import Path


class CharTokenizer:
    """Tokenizer caractère par caractère simple et déterministe."""

    def __init__(self, chars: list[str] | None = None):
        self.chars: list[str] = chars or []
        self.stoi: dict[str, int] = {ch: i for i, ch in enumerate(self.chars)}
        self.itos: dict[int, str] = {i: ch for i, ch in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def fit(self, text: str) -> "CharTokenizer":
        self.chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        return self

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join([self.itos[i] for i in ids])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.chars, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        chars = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(chars=chars)