"""
Standalone CLI & Gradio inference script for Zipformer-CR-CTC v2 (20.15M, 50 Hz).

Examples:
    # Transcribe an audio file (downloads best_wer_model.pt from HF if missing locally)
    python3 infer.py --audio sample.wav --device cpu

    # Use a local checkpoint with Beam-25 + 45k lexicon decoding
    python3 infer.py --audio sample.wav --checkpoint weights/best_wer_model.pt --beam-width 25

    # Launch interactive Gradio UI
    python3 infer.py --gradio --checkpoint weights/best_wer_model.pt --device cpu --port 7860
"""

import argparse
import os
import time
from typing import Tuple

import soundfile as sf
import torch
import torchaudio
import yaml

from src.decoder import ASRDecoder
from src.features import LogMelFeatureExtractor
from src.tokenizer import CharCTCTokenizer
from src.zipformer import NonStreamingZipformerCRCTC

DEFAULT_HF_REPO = "JaiJaya/zipformer-asr"
DEFAULT_CKPT_NAME = "best_wer_model.pt"


def resolve_checkpoint(ckpt_path: str, hf_repo: str) -> str:
    if os.path.isfile(ckpt_path):
        return ckpt_path
    from huggingface_hub import hf_hub_download

    os.makedirs(os.path.dirname(ckpt_path) or "weights", exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=hf_repo,
        filename=DEFAULT_CKPT_NAME,
        local_dir=os.path.dirname(ckpt_path) or "weights",
    )
    return downloaded


def load_pipeline(config_path: str, ckpt_path: str, hf_repo: str, device: torch.device, beam_width: int):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tokenizer = CharCTCTokenizer()
    feat_extractor = LogMelFeatureExtractor(
        sample_rate=cfg["data"]["sample_rate"],
        n_mels=cfg["data"]["n_mels"],
        win_length=cfg["data"]["win_length"],
        hop_length=cfg["data"]["hop_length"],
        n_fft=cfg["data"]["n_fft"],
    )
    decoder = ASRDecoder(
        tokenizer,
        manifest_dir=cfg["data"].get("manifest_dir", "data/manifests"),
        use_lexicon_beam=(beam_width > 1),
        beam_width=beam_width,
    )

    model = NonStreamingZipformerCRCTC(cfg).to(device)
    resolved_ckpt = resolve_checkpoint(ckpt_path, hf_repo)
    ckpt = torch.load(resolved_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, feat_extractor, decoder, ckpt, resolved_ckpt


@torch.inference_mode()
def transcribe_file(
    audio_path: str,
    model: NonStreamingZipformerCRCTC,
    feat_extractor: LogMelFeatureExtractor,
    decoder: ASRDecoder,
    device: torch.device,
    beam_width: int = 25,
) -> Tuple[str, str, float, float]:
    wav, sr = sf.read(audio_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav_t = torch.from_numpy(wav)
    if sr != 16000:
        wav_t = torchaudio.functional.resample(wav_t, sr, 16000)

    duration_sec = float(wav_t.shape[0]) / 16000.0
    peak = wav_t.abs().max().clamp(min=1e-5)
    wav_t = (wav_t / peak) * 0.85

    t0 = time.perf_counter()
    feats = feat_extractor.extract_single(wav_t, apply_vtlp=False).unsqueeze(0).to(device)
    feat_lens = torch.tensor([feats.shape[1]], dtype=torch.long, device=device)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        log_probs, out_lens = model(feats, feat_lens)

    greedy_text = decoder.decode_batch_greedy(log_probs, out_lens)[0]
    beam_text = (
        decoder.decode_batch_beam(log_probs, out_lens, beam_width=beam_width)[0]
        if beam_width > 1
        else greedy_text
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return beam_text, greedy_text, duration_sec, latency_ms


def main():
    parser = argparse.ArgumentParser(description="Zipformer-CR-CTC v2 Inference CLI / Gradio App")
    parser.add_argument("--config", type=str, default="configs/zipformer_crctc_1000h.yaml")
    parser.add_argument("--checkpoint", type=str, default="weights/best_wer_model.pt")
    parser.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--beam-width", type=int, default=25)
    parser.add_argument("--audio", type=str, default=None, help="Path to audio file (.wav/.flac/.mp3)")
    parser.add_argument("--gradio", action="store_true", help="Launch Gradio web interface")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    model, feat_extractor, decoder, ckpt, resolved_ckpt = load_pipeline(
        args.config, args.checkpoint, args.hf_repo, device, args.beam_width
    )
    step = ckpt.get("global_step", 0)
    hrs = ckpt.get("total_audio_hours_seen", 0.0)
    print(f"Loaded {resolved_ckpt} | Step: {step:,} | Audio Seen: {hrs:.1f}h | Device: {device}")

    if args.gradio:
        import gradio as gr

        def _ui_transcribe(audio_path: str):
            if not audio_path or not os.path.isfile(audio_path):
                return "", "", "Provide an audio recording or file."
            beam_txt, greedy_txt, dur, lat_ms = transcribe_file(
                audio_path, model, feat_extractor, decoder, device, args.beam_width
            )
            rtf = (lat_ms / 1000.0) / max(dur, 1e-4)
            return beam_txt, greedy_txt, f"{dur:.2f}s audio | {lat_ms:.1f} ms ({1.0/max(rtf,1e-6):.1f}x RT on {device})"

        demo = gr.Interface(
            fn=_ui_transcribe,
            inputs=gr.Audio(sources=["microphone", "upload"], type="filepath", label="Input Speech (16 kHz)"),
            outputs=[
                gr.Textbox(label="Beam-25 + Lexicon Output"),
                gr.Textbox(label="Raw Greedy CTC Output"),
                gr.Textbox(label="Latency & RTF"),
            ],
            title="Zipformer-CR-CTC v2 (20.15M, 50 Hz) — Experimental ASR",
        )
        demo.launch(server_name="127.0.0.1", server_port=args.port)
        return

    if not args.audio:
        parser.error("Provide --audio <path> or --gradio")

    beam_txt, greedy_txt, dur, lat_ms = transcribe_file(
        args.audio, model, feat_extractor, decoder, device, args.beam_width
    )
    rtf = (lat_ms / 1000.0) / max(dur, 1e-4)
    print(f"Audio     : {args.audio} ({dur:.2f}s)")
    print(f"Beam-{args.beam_width:<2d}   : {beam_txt}")
    print(f"Greedy    : {greedy_txt}")
    print(f"Latency   : {lat_ms:.1f} ms (RTF {rtf:.5f}, {1.0/max(rtf,1e-6):.1f}x real-time on {device})")


if __name__ == "__main__":
    main()
