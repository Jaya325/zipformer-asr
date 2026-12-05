import re
from typing import List


class CharCTCTokenizer:
    """
    29-token Character CTC Vocabulary:
    0: <blank>, 1: ' ', 2..27: 'a'..'z', 28: "'"
    """

    def __init__(self):
        self.blank_id = 0
        self.tokens = ["<blank>", " "] + [chr(i) for i in range(ord("a"), ord("z") + 1)] + ["'"]
        self.char2id = {ch: idx for idx, ch in enumerate(self.tokens)}
        self.id2char = {idx: ch for idx, ch in enumerate(self.tokens)}

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def normalize_text(self, text: str) -> str:
        if not text:
            return ""
        text = text.lower().strip()
        text = re.sub(r"<[^>]+>|\[[^\]]+\]|\([^)]+\)", " ", text)
        text = re.sub(r"[^a-z' ]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def encode(self, text: str) -> List[int]:
        clean = self.normalize_text(text)
        return [self.char2id[c] for c in clean if c in self.char2id]

    def decode_greedy(self, token_ids: List[int]) -> str:
        chars = []
        prev = self.blank_id
        for idx in token_ids:
            if idx != self.blank_id and idx != prev:
                chars.append(self.id2char.get(idx, ""))
            prev = idx
        return re.sub(r"\s+", " ", "".join(chars)).strip()

    def get_labels_for_pyctcdecode(self) -> List[str]:
        return [""] + self.tokens[1:]
