"""
Pure-CPU 5-Sample Live Checkpoint Inspector (Zero GPU / Zero Training Interruption).
Run anytime during training:
    ./venv/bin/python check_samples.py
"""
import argparse
import os
import time

# Force 100% CPU execution so GPU training is NEVER touched or slowed down!
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import yaml

from src.dataset import ManifestEvalDataset
from src.decoder import ASRDecoder
from src.features import LogMelFeatureExtractor
from src.tokenizer import CharCTCTokenizer
from src.utils import compute_wer_cer
from src.zipformer import NonStreamingZipformerCRCTC

torch.set_num_threads(2)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/zipformer_crctc_1000h.yaml")
    parser.add_argument("--num-samples", type=int, default=5)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    best_ckpt = "checkpoints/best_wer_model.pt"
    latest_ckpt = "checkpoints/latest_model.pt"
    ckpt_path = best_ckpt if os.path.isfile(best_ckpt) else latest_ckpt

    if not os.path.isfile(ckpt_path):
        print("⏳ No checkpoint saved yet! Wait until Step 500 for the first checkpoint.")
        return

    device = torch.device("cpu")
    tokenizer = CharCTCTokenizer()
    model = NonStreamingZipformerCRCTC(cfg).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    step = ckpt.get("global_step", 0)
    hours = ckpt.get("total_audio_hours_seen", 0.0)
    best_wer = ckpt.get("best_wer", 100.0)

    print("================================================================================")
    print(" 🔍 PURE-CPU LIVE CHECKPOINT SAMPLE INSPECTOR (Zero GPU Impact)")
    print(f" 📂 Checkpoint : {ckpt_path}")
    print(f" 📈 Step       : {step} | Audio Hours Seen: {hours:.2f}h | Best Val WER: {best_wer:.2f}%")
    print("================================================================================")

    feat_extractor = LogMelFeatureExtractor()
    decoder = ASRDecoder(
        tokenizer, manifest_dir=cfg["data"]["manifest_dir"], use_lexicon_beam=True, beam_width=25
    )

    manifest_dir = cfg["data"]["manifest_dir"]
    manifests = [
        os.path.join(manifest_dir, "dev-clean.jsonl"),
        os.path.join(manifest_dir, "dev-other.jsonl"),
    ]
    ds = ManifestEvalDataset(manifests, tokenizer, feat_extractor)
    if len(ds) == 0:
        print("No local validation manifest samples found in data/manifests!")
        return

    # Pick 5 evenly spaced diverse utterances across dev-clean & dev-other
    indices = [int(i * (len(ds) - 1) / max(1, args.num_samples - 1)) for i in range(args.num_samples)]

    refs, hyps_greedy, hyps_beam = [], [], []
    for idx_num, ds_idx in enumerate(indices, 1):
        item = ds[ds_idx]
        feats = item["feats"].unsqueeze(0).to(device)
        feat_lens = torch.tensor([item["feat_len"]], dtype=torch.long, device=device)

        t0 = time.time()
        log_probs, out_lens = model(feats, feat_lens)
        greedy_txt = decoder.decode_batch_greedy(log_probs, out_lens)[0]
        beam_txt = decoder.decode_batch_beam(log_probs, out_lens, beam_width=25)[0]
        dt_ms = (time.time() - t0) * 1000.0

        ref_txt = item["text"]
        s_wer, s_cer = compute_wer_cer([ref_txt], [beam_txt])
        s_acc = max(0.0, 100.0 - s_wer)

        refs.append(ref_txt)
        hyps_greedy.append(greedy_txt)
        hyps_beam.append(beam_txt)

        print(f"\n--- Sample [{idx_num}/{args.num_samples}] ({item['duration_sec']:.1f}s | CPU Latency: {dt_ms:.0f}ms) ---")
        print(f" 🎯 REF     : {ref_txt}")
        print(f" 🔤 GREEDY  : {greedy_txt}")
        print(f" 🏆 BEAM-25 : {beam_txt}")
        print(f" 📊 Metrics : WER: {s_wer:.2f}% | CER: {s_cer:.2f}% | Word Accuracy: {s_acc:.2f}%")

    avg_wer_g, avg_cer_g = compute_wer_cer(refs, hyps_greedy)
    avg_wer_b, avg_cer_b = compute_wer_cer(refs, hyps_beam)
    print("\n================================================================================")
    print(
        f" 📌 5-SAMPLE SUMMARY -> Beam-25 WER: {avg_wer_b:.2f}% (WordAcc: {max(0.0, 100.0 - avg_wer_b):.2f}%) | "
        f"CER: {avg_cer_b:.2f}% (CharAcc: {max(0.0, 100.0 - avg_cer_b):.2f}%) | Greedy WER: {avg_wer_g:.2f}%"
    )
    print("================================================================================")


if __name__ == "__main__":
    main()
