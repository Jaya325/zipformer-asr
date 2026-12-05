import json
import os
from typing import Dict, List

import soundfile as sf
import torch
from torch.utils.data import Dataset
import torchaudio

from src.features import LogMelFeatureExtractor
from src.tokenizer import CharCTCTokenizer


class ManifestEvalDataset(Dataset):
    def __init__(
        self,
        manifest_paths: List[str],
        tokenizer: CharCTCTokenizer,
        feature_extractor: LogMelFeatureExtractor,
        sample_rate: int = 16000,
        max_duration: float = 25.0,
    ):
        self.tokenizer = tokenizer
        self.feature_extractor = feature_extractor
        self.sample_rate = sample_rate
        self.samples = []

        for path in manifest_paths:
            if not os.path.isfile(path):
                continue
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                        dur = float(item.get("duration", 5.0))
                        audio_path = item.get("audio_filepath") or item.get("audio_path") or ""
                        if not os.path.isfile(audio_path):
                            alt_path = os.path.join(os.path.expanduser("~/tiny_ctc_asr"), audio_path)
                            if os.path.isfile(alt_path):
                                audio_path = alt_path
                        if os.path.isfile(audio_path) and 0.3 <= dur <= max_duration:
                            item["resolved_path"] = audio_path
                            self.samples.append(item)
                    except Exception:
                        continue

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        item = self.samples[idx]
        wav, sr = sf.read(item["resolved_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav_t = torch.from_numpy(wav)
        if sr != self.sample_rate:
            wav_t = torchaudio.functional.resample(wav_t, sr, self.sample_rate)

        feats = self.feature_extractor.extract_single(wav_t, apply_vtlp=False)
        text = self.tokenizer.normalize_text(item.get("text", ""))
        targets = torch.tensor(self.tokenizer.encode(text), dtype=torch.long)
        duration_sec = float(wav_t.shape[0]) / float(self.sample_rate)
        return {
            "feats": feats,
            "feat_len": feats.shape[0],
            "targets": targets,
            "target_len": targets.shape[0],
            "text": text,
            "duration_sec": duration_sec,
            "audio_path": item["resolved_path"],
        }


def asr_collate_fn(batch: List[Dict]) -> Dict:
    batch = [b for b in batch if b is not None and b["feat_len"] > 8 and b["target_len"] > 0]
    if not batch:
        return {}

    B = len(batch)
    max_feat_len = max(b["feat_len"] for b in batch)
    feat_dim = batch[0]["feats"].shape[1]
    max_tgt_len = max(b["target_len"] for b in batch)

    feats = torch.zeros((B, max_feat_len, feat_dim), dtype=torch.float32)
    feat_lens = torch.zeros(B, dtype=torch.long)
    targets = torch.zeros((B, max_tgt_len), dtype=torch.long)
    target_lens = torch.zeros(B, dtype=torch.long)
    texts = []
    total_duration_sec = 0.0

    for i, b in enumerate(batch):
        fl = b["feat_len"]
        tl = b["target_len"]
        feats[i, :fl, :] = b["feats"]
        feat_lens[i] = fl
        targets[i, :tl] = b["targets"]
        target_lens[i] = tl
        texts.append(b["text"])
        total_duration_sec += b["duration_sec"]

    return {
        "feats": feats,
        "feat_lens": feat_lens,
        "targets": targets,
        "target_lens": target_lens,
        "texts": texts,
        "batch_duration_sec": total_duration_sec,
    }
