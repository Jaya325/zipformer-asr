import logging
import os
import re
from typing import List, Optional

logging.getLogger("pyctcdecode").setLevel(logging.ERROR)

from pyctcdecode import build_ctcdecoder
import torch

from src.tokenizer import CharCTCTokenizer


def build_40k_english_indian_vocab(manifest_dir: str = "data/manifests") -> List[str]:
    word_counts = {}

    priority_words = [
        "artificial", "intelligence", "changing", "modern", "world", "machine", "learning",
        "deep", "neural", "network", "transformer", "zipformer", "conformer", "streaming",
        "recognition", "automatic", "speech", "transcription", "accuracy", "latency",
        "deployment", "parameter", "architecture", "algorithm", "engineering", "technology",
        "hyderabad", "bangalore", "chennai", "mumbai", "delhi", "india", "indian", "telugu",
        "professor", "lecture", "university", "institute", "research", "production", "server",
        "application", "microphone", "realtime", "dataset", "training", "validation", "benchmark",
    ]
    for w in priority_words:
        word_counts[w] = 10000

    if os.path.isdir(manifest_dir):
        for fname in os.listdir(manifest_dir):
            if not fname.endswith(".json") and not fname.endswith(".jsonl"):
                continue
            fpath = os.path.join(manifest_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    for line in f:
                        for w in re.findall(r"[a-z']+", line.lower()):
                            if len(w) > 1 or w in ("a", "i"):
                                word_counts[w] = word_counts.get(w, 0) + 1
            except Exception:
                continue

    dict_path = "/usr/share/dict/words"
    if os.path.isfile(dict_path):
        try:
            with open(dict_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    w = line.strip().lower()
                    if re.fullmatch(r"[a-z']+", w) and len(w) >= 2:
                        word_counts[w] = word_counts.get(w, 0) + 1
        except Exception:
            pass

    sorted_words = sorted(word_counts.keys(), key=lambda k: word_counts[k], reverse=True)
    return sorted_words[:45000]


class ASRDecoder:
    def __init__(
        self,
        tokenizer: CharCTCTokenizer,
        manifest_dir: str = "data/manifests",
        use_lexicon_beam: bool = True,
        beam_width: int = 25,
    ):
        self.tokenizer = tokenizer
        self.beam_width = beam_width
        self.ctc_decoder = None

        if use_lexicon_beam:
            try:
                unigrams = build_40k_english_indian_vocab(manifest_dir)
                labels = self.tokenizer.get_labels_for_pyctcdecode()
                self.ctc_decoder = build_ctcdecoder(
                    labels=labels,
                    unigrams=unigrams,
                )
            except Exception:
                self.ctc_decoder = None

    def decode_batch_greedy(self, log_probs: torch.Tensor, out_lens: torch.Tensor) -> List[str]:
        preds = torch.argmax(log_probs, dim=-1).cpu().tolist()
        lens = out_lens.cpu().tolist()
        results = []
        for seq, length in zip(preds, lens):
            results.append(self.tokenizer.decode_greedy(seq[:length]))
        return results

    def decode_batch_beam(
        self, log_probs: torch.Tensor, out_lens: torch.Tensor, beam_width: Optional[int] = None
    ) -> List[str]:
        if self.ctc_decoder is None:
            return self.decode_batch_greedy(log_probs, out_lens)

        bw = beam_width or self.beam_width
        lp_np = log_probs.detach().cpu().float().numpy()
        lens = out_lens.detach().cpu().tolist()
        hyps = []
        for i, length in enumerate(lens):
            valid_lp = lp_np[i, :length, :]
            text = self.ctc_decoder.decode(valid_lp, beam_width=bw)
            hyps.append(re.sub(r"\s+", " ", text).strip())
        return hyps
