import glob
import os
import random
from typing import Optional, Tuple

import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


class FastAudioAugmenter:
    """
    Fast vectorized audio & acoustic perturbation for Indian English & Live Mic robustness.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        noise_dir: Optional[str] = None,
        speed_perturb: bool = True,
        noise_prob: float = 0.4,
        snr_min_db: float = 5.0,
        snr_max_db: float = 22.0,
    ):
        self.sample_rate = sample_rate
        self.speed_perturb = speed_perturb
        self.noise_prob = noise_prob
        self.snr_min_db = snr_min_db
        self.snr_max_db = snr_max_db
        self.noise_bank = []

        if noise_dir and os.path.isdir(noise_dir):
            wav_files = glob.glob(os.path.join(noise_dir, "**", "*.wav"), recursive=True)
            wav_files += glob.glob(os.path.join(noise_dir, "**", "*.flac"), recursive=True)
            random.shuffle(wav_files)
            for nf in wav_files[:96]:
                try:
                    data, sr = sf.read(nf, dtype="float32")
                    if data.ndim > 1:
                        data = data.mean(axis=1)
                    if sr == sample_rate and len(data) > sample_rate:
                        self.noise_bank.append(torch.from_numpy(data))
                except Exception:
                    continue

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        if self.speed_perturb and random.random() < 0.65:
            factor = random.choice([0.9, 0.95, 1.05, 1.1])
            new_len = max(1600, int(waveform.shape[0] / factor))
            waveform = F.interpolate(
                waveform.view(1, 1, -1), size=new_len, mode="linear", align_corners=False
            ).view(-1)

        if random.random() < 0.5:
            gain = random.uniform(0.6, 1.35)
            waveform = waveform * gain

        if self.noise_bank and random.random() < self.noise_prob:
            noise = random.choice(self.noise_bank)
            w_len = waveform.shape[0]
            if noise.shape[0] < w_len:
                repeats = (w_len // noise.shape[0]) + 1
                noise = noise.repeat(repeats)[:w_len]
            else:
                start = random.randint(0, noise.shape[0] - w_len)
                noise = noise[start : start + w_len]

            sig_rms = waveform.pow(2).mean().sqrt().clamp(min=1e-5)
            noise_rms = noise.pow(2).mean().sqrt().clamp(min=1e-5)
            snr_db = random.uniform(self.snr_min_db, self.snr_max_db)
            target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
            waveform = waveform + noise * (target_noise_rms / noise_rms)

        return waveform.clamp(-1.0, 1.0)


class LogMelFeatureExtractor(nn.Module):
    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        win_length: int = 400,
        hop_length: int = 160,
        n_fft: int = 512,
        vtlp_prob: float = 0.35,
        freq_mask_num: int = 2,
        freq_mask_width: int = 24,
        time_mask_num: int = 5,
        time_mask_width: int = 40,
        max_time_mask_ratio: float = 0.22,
    ):
        super().__init__()
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.vtlp_prob = vtlp_prob
        self.freq_mask_num = freq_mask_num
        self.freq_mask_width = freq_mask_width
        self.time_mask_num = time_mask_num
        self.time_mask_width = time_mask_width
        self.max_time_mask_ratio = max_time_mask_ratio

        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=20.0,
            f_max=7600.0,
            power=2.0,
            normalized=False,
        )

    @torch.no_grad()
    def extract_single(self, waveform: torch.Tensor, apply_vtlp: bool = False) -> torch.Tensor:
        mel = self.mel_spec(waveform.unsqueeze(0)).squeeze(0)
        log_mel = torch.log(mel.clamp(min=1e-10)).transpose(0, 1).contiguous()

        if apply_vtlp and random.random() < self.vtlp_prob and log_mel.shape[0] > 4:
            warp_scale = random.uniform(0.90, 1.10)
            T, F_dim = log_mel.shape
            warped_f = max(40, int(F_dim * warp_scale))
            warped = F.interpolate(
                log_mel.unsqueeze(0).unsqueeze(0),
                size=(T, warped_f),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).squeeze(0)
            if warped_f > F_dim:
                log_mel = warped[:, :F_dim]
            elif warped_f < F_dim:
                pad = log_mel[:, warped_f:]
                log_mel = torch.cat([warped, pad], dim=-1)

        mean = log_mel.mean(dim=0, keepdim=True)
        std = log_mel.std(dim=0, keepdim=True).clamp(min=1e-5)
        log_mel = (log_mel - mean) / std
        return log_mel

    @torch.no_grad()
    def apply_spec_augment(self, feats: torch.Tensor, feat_lens: torch.Tensor) -> torch.Tensor:
        out = feats.clone()
        B, T, F_dim = out.shape
        for b in range(B):
            valid_t = int(feat_lens[b].item())
            if valid_t <= 10:
                continue
            for _ in range(self.freq_mask_num):
                f_w = random.randint(1, self.freq_mask_width)
                f0 = random.randint(0, max(0, F_dim - f_w))
                out[b, :valid_t, f0 : f0 + f_w] = 0.0

            max_total_mask = int(valid_t * self.max_time_mask_ratio)
            masked_so_far = 0
            for _ in range(self.time_mask_num):
                if masked_so_far >= max_total_mask:
                    break
                t_w = random.randint(1, min(self.time_mask_width, max(1, max_total_mask - masked_so_far)))
                t0 = random.randint(0, max(0, valid_t - t_w))
                out[b, t0 : t0 + t_w, :] = 0.0
                masked_so_far += t_w
        return out

    @torch.no_grad()
    def make_cr_ctc_views(
        self, feats: torch.Tensor, feat_lens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        view1 = self.apply_spec_augment(feats, feat_lens)
        view2 = self.apply_spec_augment(feats, feat_lens)
        return view1, view2
