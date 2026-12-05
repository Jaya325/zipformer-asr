import logging
import math
import os
import random
from typing import List, Tuple

import jiwer
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(log_file: str) -> logging.Logger:
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    for noisy_name in [
        "httpx",
        "httpcore",
        "urllib3",
        "huggingface_hub",
        "datasets",
        "filelock",
        "fsspec",
    ]:
        noisy_logger = logging.getLogger(noisy_name)
        noisy_logger.setLevel(logging.ERROR)
        noisy_logger.propagate = False

    logger = logging.getLogger("zipformer_v2")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def compute_wer_cer(references: List[str], hypotheses: List[str]) -> Tuple[float, float]:
    valid_refs, valid_hyps = [], []
    for r, h in zip(references, hypotheses):
        r_clean = r.strip()
        if r_clean:
            valid_refs.append(r_clean)
            valid_hyps.append(h.strip())
    if not valid_refs:
        return 100.0, 100.0
    wer = jiwer.wer(valid_refs, valid_hyps) * 100.0
    cer = jiwer.cer(valid_refs, valid_hyps) * 100.0
    return float(wer), float(cer)


class WarmupCosineScheduler:
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        max_steps: int,
        peak_lr: float,
        min_lr: float = 1e-5,
    ):
        self.optimizer = optimizer
        self.warmup_steps = max(1, warmup_steps)
        self.max_steps = max(self.warmup_steps + 1, max_steps)
        self.peak_lr = peak_lr
        self.min_lr = min_lr
        self.current_step = 0

    def step(self, step_num: int = None) -> float:
        if step_num is not None:
            self.current_step = step_num
        else:
            self.current_step += 1

        if self.current_step < self.warmup_steps:
            lr = self.peak_lr * (self.current_step / float(self.warmup_steps))
        elif self.current_step >= self.max_steps:
            lr = self.min_lr
        else:
            progress = (self.current_step - self.warmup_steps) / float(self.max_steps - self.warmup_steps)
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            lr = self.min_lr + (self.peak_lr - self.min_lr) * cosine_decay

        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        return lr
