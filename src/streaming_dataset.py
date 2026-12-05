import io
import os
import queue
import random
import threading
import time
from typing import Dict, Iterator, List, Optional, Tuple

from huggingface_hub import HfApi, hf_hub_download
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from torch.utils.data import IterableDataset, get_worker_info
import torchaudio

from src.features import FastAudioAugmenter, LogMelFeatureExtractor
from src.tokenizer import CharCTCTokenizer


def discover_all_parquet_shards(sources_cfg: List[Dict], logger=None) -> List[Tuple[str, str, str]]:
    api = HfApi()
    master_shards: List[Tuple[str, str, str]] = []

    for src in sources_cfg:
        repo_id = src["repo_id"]
        patterns = src.get("subfolder_patterns", [])
        max_shards = src.get("max_shards", None)
        desc = src.get("desc", repo_id)

        try:
            all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
            matched = []
            for f in all_files:
                if not f.endswith(".parquet"):
                    continue
                if not patterns or any(p in f for p in patterns):
                    matched.append(f)
            matched.sort()
            if max_shards is not None and len(matched) > int(max_shards):
                matched = matched[: int(max_shards)]

            for m in matched:
                master_shards.append((repo_id, m, desc))
            if logger:
                logger.info(f"[ShardDiscovery] {repo_id} ({desc}): found {len(matched)} parquet shards")
        except Exception as e:
            if logger:
                logger.warning(f"[ShardDiscovery] Could not list {repo_id}: {e}")

    return master_shards


class RollingParquetStreamDataset(IterableDataset):
    def __init__(
        self,
        master_shards: List[Tuple[str, str, str]],
        tokenizer: CharCTCTokenizer,
        feature_extractor: LogMelFeatureExtractor,
        augmenter: FastAudioAugmenter,
        cache_dir: str = "data/shard_cache",
        max_cached_shards_per_worker: int = 3,
        sample_rate: int = 16000,
        min_duration: float = 0.6,
        max_duration: float = 15.0,
        seed: int = 42,
    ):
        super().__init__()
        self.master_shards = list(master_shards)
        self.tokenizer = tokenizer
        self.feature_extractor = feature_extractor
        self.augmenter = augmenter
        self.cache_dir = cache_dir
        self.max_cached = max(2, int(max_cached_shards_per_worker))
        self.sample_rate = sample_rate
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.seed = seed

    def _extract_audio_and_text(self, row: Dict) -> Tuple[Optional[np.ndarray], int, Optional[str]]:
        text = (
            row.get("text")
            or row.get("transcript")
            or row.get("sentence")
            or row.get("normalized_text")
        )
        if not text or not isinstance(text, str):
            return None, 0, None

        audio_obj = (
            row.get("audio")
            or row.get("original")
            or row.get("original_non_native_audio")
        )
        if audio_obj is None:
            return None, 0, None

        if isinstance(audio_obj, dict):
            raw_bytes = audio_obj.get("bytes")
            if raw_bytes:
                wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                return wav, int(sr), text
            arr = audio_obj.get("array")
            sr = audio_obj.get("sampling_rate", self.sample_rate)
            if arr is not None:
                wav = np.asarray(arr, dtype=np.float32)
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                return wav, int(sr), text
        elif isinstance(audio_obj, (bytes, bytearray)):
            wav, sr = sf.read(io.BytesIO(audio_obj), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            return wav, int(sr), text

        return None, 0, None

    def _download_shard_to_worker_cache(
        self, repo_id: str, filename: str, worker_cache_dir: str, shard_uid: int
    ) -> Optional[str]:
        safe_name = f"shard_{shard_uid:06d}_" + repo_id.replace("/", "_") + "_" + filename.replace("/", "_")
        target_path = os.path.join(worker_cache_dir, safe_name)
        if os.path.isfile(target_path) and os.path.getsize(target_path) > 1024:
            return target_path

        for attempt in range(3):
            try:
                downloaded = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    repo_type="dataset",
                    local_dir=os.path.join(worker_cache_dir, "_hf_tmp"),
                )
                if os.path.isfile(downloaded):
                    os.replace(downloaded, target_path)
                    return target_path
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        return None

    def __iter__(self) -> Iterator[Dict]:
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        worker_cache_dir = os.path.join(self.cache_dir, f"worker_{worker_id}")
        os.makedirs(worker_cache_dir, exist_ok=True)

        rng = random.Random(self.seed + worker_id * 997)
        ready_queue: "queue.Queue[Tuple[str, str, str]]" = queue.Queue(maxsize=self.max_cached)
        stop_event = threading.Event()

        def prefetch_loop():
            # First enqueue any valid complete parquet shards already in this worker's cache dir
            for existing_f in sorted(os.listdir(worker_cache_dir)):
                if existing_f.endswith(".parquet"):
                    ep = os.path.join(worker_cache_dir, existing_f)
                    if os.path.isfile(ep) and os.path.getsize(ep) > 1024 * 1024:
                        ready_queue.put((ep, "cached", existing_f))

            cycle = 0
            while not stop_event.is_set():
                shards_copy = list(self.master_shards)
                rng.shuffle(shards_copy)
                worker_shards = shards_copy[worker_id::num_workers]
                for idx, (repo_id, fname, desc) in enumerate(worker_shards):
                    if stop_event.is_set():
                        break
                    uid = cycle * 100000 + idx
                    local_path = self._download_shard_to_worker_cache(
                        repo_id, fname, worker_cache_dir, uid
                    )
                    if local_path and os.path.isfile(local_path):
                        ready_queue.put((local_path, repo_id, fname))
                cycle += 1

        prefetch_thread = threading.Thread(target=prefetch_loop, daemon=True)
        prefetch_thread.start()

        try:
            while True:
                local_parquet_path, repo_id, fname = ready_queue.get()
                try:
                    pf = pq.ParquetFile(local_parquet_path)
                    num_row_groups = pf.num_row_groups
                    rg_indices = list(range(num_row_groups))
                    rng.shuffle(rg_indices)

                    for rg_idx in rg_indices:
                        table = pf.read_row_group(rg_idx)
                        rows = table.to_pylist()
                        rng.shuffle(rows)

                        for row in rows:
                            try:
                                wav, sr, raw_text = self._extract_audio_and_text(row)
                                if wav is None or raw_text is None:
                                    continue

                                dur = float(len(wav)) / float(sr)
                                if dur < self.min_duration or dur > self.max_duration:
                                    continue

                                norm_text = self.tokenizer.normalize_text(raw_text)
                                token_ids = self.tokenizer.encode(norm_text)
                                if len(token_ids) < 2:
                                    continue

                                wav_t = torch.from_numpy(wav)
                                if sr != self.sample_rate:
                                    wav_t = torchaudio.functional.resample(wav_t, sr, self.sample_rate)

                                wav_t = self.augmenter(wav_t)
                                feats = self.feature_extractor.extract_single(wav_t, apply_vtlp=True)

                                if (feats.shape[0] // 2) <= len(token_ids) + 2:
                                    continue

                                yield {
                                    "feats": feats,
                                    "feat_len": feats.shape[0],
                                    "targets": torch.tensor(token_ids, dtype=torch.long),
                                    "target_len": len(token_ids),
                                    "text": norm_text,
                                    "duration_sec": dur,
                                }
                            except Exception:
                                continue
                except Exception:
                    pass
                finally:
                    # Delete finished shard immediately so disk never fills and next shard downloads
                    if os.path.isfile(local_parquet_path):
                        try:
                            os.remove(local_parquet_path)
                        except OSError:
                            pass
        finally:
            stop_event.set()
