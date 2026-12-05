import os
import time
from typing import Tuple

import gradio as gr
import soundfile as sf
import torch
import torchaudio
import yaml

from src.decoder import ASRDecoder
from src.features import LogMelFeatureExtractor
from src.tokenizer import CharCTCTokenizer
from src.zipformer import NonStreamingZipformerCRCTC

CONFIG_PATH = "configs/zipformer_crctc_1000h.yaml"
BEST_CKPT = "checkpoints/best_wer_model.pt"
LATEST_CKPT = "checkpoints/latest_model.pt"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOKENIZER = CharCTCTokenizer()
FEAT_EXTRACTOR = LogMelFeatureExtractor()
DECODER = ASRDecoder(TOKENIZER, manifest_dir=CFG["data"]["manifest_dir"], use_lexicon_beam=True, beam_width=25)
MODEL = NonStreamingZipformerCRCTC(CFG).to(DEVICE)
MODEL.eval()


def load_active_checkpoint() -> str:
    ckpt_path = BEST_CKPT if os.path.isfile(BEST_CKPT) else LATEST_CKPT
    if os.path.isfile(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        MODEL.load_state_dict(ckpt["model_state_dict"])
        MODEL.eval()
        step = ckpt.get("global_step", 0)
        hrs = ckpt.get("total_audio_hours_seen", 0.0)
        b_wer = ckpt.get("best_wer", 100.0)
        return f"Loaded `{ckpt_path}` | Step: {step} | Hours Trained: {hrs:.1f}h | Best Val WER: {b_wer:.2f}%"
    return "Warning: No checkpoint found yet!"


@torch.no_grad()
def transcribe_audio(audio_path: str) -> Tuple[str, str, str]:
    status = load_active_checkpoint()
    if not audio_path or not os.path.isfile(audio_path):
        return "", "", status

    t0 = time.time()
    wav, sr = sf.read(audio_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav_t = torch.from_numpy(wav)
    if sr != 16000:
        wav_t = torchaudio.functional.resample(wav_t, sr, 16000)

    peak = wav_t.abs().max().clamp(min=1e-5)
    wav_t = (wav_t / peak) * 0.85

    feats = FEAT_EXTRACTOR.extract_single(wav_t, apply_vtlp=False).unsqueeze(0).to(DEVICE)
    feat_lens = torch.tensor([feats.shape[1]], dtype=torch.long, device=DEVICE)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
        log_probs, out_lens = MODEL(feats, feat_lens)

    beam_text = DECODER.decode_batch_beam(log_probs, out_lens, beam_width=25)[0]
    greedy_text = DECODER.decode_batch_greedy(log_probs, out_lens)[0]
    latency_ms = (time.time() - t0) * 1000.0
    info = f"{status} | Inference Latency: {latency_ms:.1f} ms"
    return beam_text, greedy_text, info


with gr.Blocks(title="Zipformer-V2 + CR-CTC Live ASR") as demo:
    gr.Markdown("## 🎙️ Non-Streaming Zipformer-S (~22M) + CR-CTC Live Speech-to-Text (Indian & Global English)")
    audio_in = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Speak into Microphone or Upload Audio")
    btn = gr.Button("Transcribe Speech", variant="primary")
    out_beam = gr.Textbox(label="Beam-25 + 45k Lexicon Transcription (Production Output)", lines=2)
    out_greedy = gr.Textbox(label="Raw Greedy CTC Output (Acoustic Diagnostics)", lines=2)
    out_status = gr.Textbox(label="Model Checkpoint & Latency Info")
    btn.click(fn=transcribe_audio, inputs=[audio_in], outputs=[out_beam, out_greedy, out_status])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
