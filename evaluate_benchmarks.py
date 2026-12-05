import argparse
import os
import time

import torch
from torch.utils.data import DataLoader
import yaml

from src.dataset import ManifestEvalDataset, asr_collate_fn
from src.decoder import ASRDecoder
from src.features import LogMelFeatureExtractor
from src.tokenizer import CharCTCTokenizer
from src.utils import compute_wer_cer
from src.zipformer import NonStreamingZipformerCRCTC


@torch.no_grad()
def evaluate_split(model, loader, decoder, device, name: str):
    refs, hyps_greedy, hyps_beam = [], [], []
    t0 = time.time()
    n_utts = 0
    for batch in loader:
        if not batch:
            continue
        feats = batch["feats"].to(device)
        feat_lens = batch["feat_lens"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            log_probs, out_lens = model(feats, feat_lens)
        refs.extend(batch["texts"])
        hyps_greedy.extend(decoder.decode_batch_greedy(log_probs, out_lens))
        hyps_beam.extend(decoder.decode_batch_beam(log_probs, out_lens, beam_width=25))
        n_utts += len(batch["texts"])
    elapsed_ms = ((time.time() - t0) * 1000.0) / max(1, n_utts)
    wer_g, cer_g = compute_wer_cer(refs, hyps_greedy)
    wer_b, cer_b = compute_wer_cer(refs, hyps_beam)
    print(
        f"[{name:15s}] Utterances: {n_utts:4d} | Beam-25 WER: {wer_b:6.2f}% | Greedy WER: {wer_g:6.2f}% | CER: {cer_b:5.2f}% | Latency: {elapsed_ms:.1f} ms/utt"
    )
    return wer_b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_wer_model.pt")
    parser.add_argument("--config", type=str, default="configs/zipformer_crctc_1000h.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = CharCTCTokenizer()
    model = NonStreamingZipformerCRCTC(cfg).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(
        f"Loaded Checkpoint: {args.checkpoint} (Step {ckpt.get('global_step', 0)}, Hours: {ckpt.get('total_audio_hours_seen', 0.0):.1f}h)"
    )

    feat_extractor = LogMelFeatureExtractor()
    decoder = ASRDecoder(tokenizer, manifest_dir=cfg["data"]["manifest_dir"], use_lexicon_beam=True, beam_width=25)

    splits = [
        ("dev-clean", ["data/manifests/dev-clean.jsonl"]),
        ("dev-other", ["data/manifests/dev-other.jsonl"]),
        ("test-clean", ["data/manifests/test-clean.jsonl"]),
        ("test-other", ["data/manifests/test-other.jsonl"]),
    ]

    for name, paths in splits:
        if os.path.isfile(paths[0]):
            ds = ManifestEvalDataset(paths, tokenizer, feat_extractor)
            loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2, collate_fn=asr_collate_fn)
            evaluate_split(model, loader, decoder, device, name)


if __name__ == "__main__":
    main()
