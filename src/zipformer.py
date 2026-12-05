from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwooshR(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x - 1.0) - 0.08 * x


class SwooshL(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x - 4.0) - 0.08 * x


class BiasNorm(nn.Module):
    """
    Strictly computed in FP32 to prevent FP16/BF16 overflow (Fixes Mistake 4).
    """

    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.log_scale = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.amp.autocast("cuda", enabled=False):
            x_fp32 = x.float()
            centered = x_fp32 - self.bias.float()
            variance = centered.pow(2).mean(dim=-1, keepdim=True)
            rms = torch.sqrt(variance + self.eps)
            scale = torch.exp(self.log_scale.float().clamp(-5.0, 5.0))
            out = (x_fp32 / rms) * scale
        return out.to(orig_dtype)


class Conv2dSubsampling(nn.Module):
    def __init__(self, in_channels: int, out_dim: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=(2, 2), padding=1),
            SwooshR(),
            nn.Conv2d(64, 128, kernel_size=3, stride=(1, 2), padding=1),
            SwooshR(),
        )
        reduced_freq = ((in_channels + 1) // 2 + 1) // 2
        self.proj = nn.Linear(128 * reduced_freq, out_dim)
        self.norm = BiasNorm(out_dim)

    def forward(self, x: torch.Tensor, x_lens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x.unsqueeze(1)
        x = self.conv(x)
        B, C, T_prime, F_prime = x.shape
        x = x.permute(0, 2, 1, 3).contiguous().view(B, T_prime, C * F_prime)
        x = self.norm(self.proj(x))
        out_lens = torch.div(x_lens + 1, 2, rounding_mode="floor").clamp(min=1, max=T_prime)
        return x, out_lens


class ZipformerConvModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()
        self.norm = BiasNorm(d_model)
        self.pw1 = nn.Linear(d_model, 2 * d_model)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.act = SwooshR()
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor = None) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = F.glu(self.pw1(x), dim=-1)
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        x = x.transpose(1, 2)
        x = self.act(self.dw(x))
        x = x.transpose(1, 2)
        x = self.drop(self.pw2(x))
        return residual + x


class ZipformerFFN(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm = BiasNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.act = SwooshL()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(ffn_dim, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.5 * self.drop2(self.fc2(self.drop1(self.act(self.fc1(self.norm(x))))))


class ZipformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        kernel_size: int = 31,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ffn1 = ZipformerFFN(d_model, ffn_dim, dropout)
        self.ffn2 = ZipformerFFN(d_model, ffn_dim, dropout)
        self.ffn3 = ZipformerFFN(d_model, ffn_dim, dropout)

        self.attn_norm = BiasNorm(d_model)
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.attn_drop = nn.Dropout(dropout)

        self.nla_norm = BiasNorm(d_model)
        self.nla_v = nn.Linear(d_model, d_model)
        self.nla_gate = nn.Linear(d_model, d_model)
        self.nla_out = nn.Linear(d_model, d_model)

        self.conv1 = ZipformerConvModule(d_model, kernel_size, dropout)
        self.conv2 = ZipformerConvModule(d_model, kernel_size, dropout)
        self.final_norm = BiasNorm(d_model)
        self.bypass_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor = None) -> torch.Tensor:
        src_orig = x
        x = self.ffn1(x)

        x_norm = self.attn_norm(x)
        attn_out, attn_weights = self.mha(
            x_norm, x_norm, x_norm, key_padding_mask=pad_mask, need_weights=True, average_attn_weights=True
        )
        x = x + self.attn_drop(attn_out)

        x = self.conv1(x, pad_mask=pad_mask)
        x = self.ffn2(x)

        nla_in = self.nla_norm(x)
        v = torch.tanh(self.nla_v(nla_in)) * torch.sigmoid(self.nla_gate(nla_in))
        nla_ctx = torch.bmm(attn_weights, v)
        x = x + self.attn_drop(self.nla_out(nla_ctx))

        x = self.conv2(x, pad_mask=pad_mask)
        x = self.ffn3(x)

        scale = self.bypass_scale.clamp(0.1, 0.9)
        x = self.final_norm(src_orig * (1.0 - scale) + x * scale)
        return x


class ZipformerStage(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_layers: int,
        num_heads: int,
        ffn_dim: int,
        kernel_size: int,
        dropout: float,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.layers = nn.ModuleList(
            [
                ZipformerEncoderLayer(out_dim, num_heads, ffn_dim, kernel_size, dropout)
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor = None) -> torch.Tensor:
        x = self.in_proj(x)
        for layer in self.layers:
            x = layer(x, pad_mask=pad_mask)
        return x


class NonStreamingZipformerCRCTC(nn.Module):
    def __init__(self, cfg: Dict):
        super().__init__()
        m_cfg = cfg["model"]
        self.downsample_factors: List[int] = m_cfg["downsample_factors"]
        self.encoder_dims: List[int] = m_cfg["encoder_dims"]
        num_layers: List[int] = m_cfg["num_layers"]
        num_heads: List[int] = m_cfg["num_heads"]
        ffn_dims: List[int] = m_cfg["ffn_dims"]
        kernels: List[int] = m_cfg["cnn_kernel_sizes"]
        dropout: float = float(m_cfg.get("dropout", 0.1))
        vocab_size: int = int(m_cfg.get("vocab_size", 29))

        self.subsampling = Conv2dSubsampling(m_cfg["n_mels"], self.encoder_dims[0])

        self.stages = nn.ModuleList()
        prev_dim = self.encoder_dims[0]
        for i in range(len(self.encoder_dims)):
            stage = ZipformerStage(
                in_dim=prev_dim,
                out_dim=self.encoder_dims[i],
                num_layers=num_layers[i],
                num_heads=num_heads[i],
                ffn_dim=ffn_dims[i],
                kernel_size=kernels[i],
                dropout=dropout,
            )
            self.stages.append(stage)
            prev_dim = self.encoder_dims[i]

        self.skip_projs = nn.ModuleList([nn.Linear(d, self.encoder_dims[-1]) for d in self.encoder_dims])
        self.final_norm = BiasNorm(self.encoder_dims[-1])
        self.ctc_head = nn.Linear(self.encoder_dims[-1], vocab_size)

    def _make_pad_mask(self, max_len: int, lens: torch.Tensor) -> torch.Tensor:
        idx = torch.arange(max_len, device=lens.device).unsqueeze(0)
        return idx >= lens.unsqueeze(1)

    def forward_encoder(self, feats: torch.Tensor, feat_lens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_50hz, lens_50hz = self.subsampling(feats, feat_lens)
        T_50 = x_50hz.shape[1]

        cur_x = x_50hz
        stage_outputs_50hz = []

        for i, stage in enumerate(self.stages):
            ds = self.downsample_factors[i]
            if ds > 1:
                T_ds = max(1, (T_50 + ds - 1) // ds)
                x_ds = F.interpolate(cur_x.transpose(1, 2), size=T_ds, mode="linear", align_corners=False).transpose(1, 2)
                lens_ds = torch.div(lens_50hz + ds - 1, ds, rounding_mode="floor").clamp(min=1, max=T_ds)
            else:
                x_ds = cur_x
                lens_ds = lens_50hz

            pad_mask = self._make_pad_mask(x_ds.shape[1], lens_ds)
            out_ds = stage(x_ds, pad_mask=pad_mask)

            if out_ds.shape[1] != T_50:
                out_50 = F.interpolate(out_ds.transpose(1, 2), size=T_50, mode="linear", align_corners=False).transpose(1, 2)
            else:
                out_50 = out_ds

            stage_outputs_50hz.append(self.skip_projs[i](out_50))
            cur_x = out_50

        fused = sum(stage_outputs_50hz) / float(len(stage_outputs_50hz))
        fused = self.final_norm(fused)
        logits = self.ctc_head(fused)
        return logits, lens_50hz

    def forward(self, feats: torch.Tensor, feat_lens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits, out_lens = self.forward_encoder(feats, feat_lens)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return log_probs, out_lens


def compute_cr_ctc_loss(
    model: NonStreamingZipformerCRCTC,
    view1: torch.Tensor,
    view2: torch.Tensor,
    feat_lens: torch.Tensor,
    targets: torch.Tensor,
    target_lens: torch.Tensor,
    kl_weight: float = 0.20,
    blank_id: int = 0,
) -> Tuple[torch.Tensor, float, float, torch.Tensor, torch.Tensor]:
    B = view1.shape[0]
    combined_feats = torch.cat([view1, view2], dim=0)
    combined_lens = torch.cat([feat_lens, feat_lens], dim=0)

    logits_all, out_lens_all = model.forward_encoder(combined_feats, combined_lens)
    logits_fp32 = logits_all.float()
    log_probs_all = F.log_softmax(logits_fp32, dim=-1)

    log_probs1 = log_probs_all[:B]
    log_probs2 = log_probs_all[B:]
    out_lens = out_lens_all[:B]

    ctc_loss_fn = nn.CTCLoss(blank=blank_id, reduction="mean", zero_infinity=True)
    loss_ctc1 = ctc_loss_fn(log_probs1.transpose(0, 1), targets, out_lens, target_lens)
    loss_ctc2 = ctc_loss_fn(log_probs2.transpose(0, 1), targets, out_lens, target_lens)
    ctc_loss = 0.5 * (loss_ctc1 + loss_ctc2)

    probs1 = log_probs1.detach().exp()
    probs2 = log_probs2.detach().exp()

    kl_1_to_2 = F.kl_div(log_probs1, probs2, reduction="none").sum(dim=-1)
    kl_2_to_1 = F.kl_div(log_probs2, probs1, reduction="none").sum(dim=-1)
    sym_kl = 0.5 * (kl_1_to_2 + kl_2_to_1)

    max_t = sym_kl.shape[1]
    valid_mask = (torch.arange(max_t, device=sym_kl.device).unsqueeze(0) < out_lens.unsqueeze(1)).float()
    kl_loss = (sym_kl * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)

    total_loss = ctc_loss + kl_weight * kl_loss
    return total_loss, float(ctc_loss.item()), float(kl_loss.item()), log_probs1.detach(), out_lens.detach()
