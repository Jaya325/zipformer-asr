<div align="center">

<img src="assets/logo.svg" alt="Zipformer-CR-CTC ASR" width="350" />

<h3>
Zipformer-CR-CTC v2 is a 20.15M-parameter Non-Streaming U-Net Zipformer Automatic Speech Recognition (ASR) model trained from scratch with Consistency-Regularized CTC (CR-CTC) at 50 Hz resolution on 1,150h+ of global & Indian English speech.
</h3>

<p>
  <a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/license-Apache--2.0-brightgreen?style=flat" alt="License" /></a>
  <a href="https://github.com/Jaya325/zipformer-asr"><img src="https://img.shields.io/badge/release-v2.0-blue?style=flat" alt="Release" /></a>
  <a href="https://huggingface.co/JaiJaya/zipformer-asr"><img src="https://img.shields.io/badge/params-20.15M%20(50%20Hz)-orange?style=flat" alt="Parameters" /></a>
  <img src="https://img.shields.io/badge/status-Experimental%20%2F%20Archived-amber?style=flat" alt="Status" />
</p>

<p>
  <a href="https://huggingface.co/JaiJaya/zipformer-asr"><img src="https://img.shields.io/badge/best%20test--clean-12.27%25%20WER%20%7C%203.78%25%20CER-teal?style=flat" alt="Best WER/CER" /></a>
  <img src="https://img.shields.io/badge/PyTorch-2.15%20%7C%20BF16-ee4c2c?logo=pytorch&style=flat" alt="PyTorch" />
  <a href="https://huggingface.co/JaiJaya/zipformer-asr"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-yellow?logo=huggingface&style=flat" alt="HF Weights" /></a>
</p>

<p>
  <a href="https://github.com/Jaya325/zipformer-asr/stargazers"><img src="https://img.shields.io/github/stars/Jaya325/zipformer-asr?style=social" alt="GitHub Stars" /></a>
  <a href="https://github.com/Jaya325/zipformer-asr/network/members"><img src="https://img.shields.io/github/forks/Jaya325/zipformer-asr?style=social" alt="GitHub Forks" /></a>
  <a href="https://github.com/Jaya325/zipformer-asr/issues"><img src="https://img.shields.io/github/issues/Jaya325/zipformer-asr?style=flat" alt="Issues" /></a>
</p>

</div>

---

## Overview

This repository releases **Zipformer-CR-CTC v2 (`NonStreamingZipformerCRCTC`)**, the winning iteration over our v1 baseline (`26.85M` params @ 25 Hz), trained from scratch on a single **NVIDIA RTX 3060 12 GB** GPU in BF16 mixed precision for **76,231 optimizer steps** (**7,173.3 cumulative audio hours seen** in `24.99 hours` with zero crashes).

> **Research Transparency Note:** While v2 achieved a **-58.3% relative WER reduction** over v1 on LibriSpeech `test-clean` (`29.42% → 12.27%`) and runs at **105.3x real-time on CPU** (`78.3x` with Beam-25), we subsequently archived this pure-CTC line and pivoted to an autoregressive Whisper Encoder-Decoder architecture due to noisy/accented error ceilings and multilingual vocabulary limits (detailed below).

---

## Training & Diagnostic Curves

### v1 (25 Hz) vs v2 (50 Hz) Convergence & Unified Benchmarks
![v1 vs v2 Training Curves and Unified Benchmarks](assets/v1_vs_v2_training_curves.png)

### v2 Training Telemetry (76,231 Steps / 7,173h Audio Seen)
![v2 Detailed Training Telemetry](assets/v2_training_curves.png)

### 25 Hz (v1) vs 50 Hz (v2) CTC Frame Emission Diagnostic
![Log-Mel Spectrogram and CTC Emission Timeline](assets/asr_spectrogram_ctc_diagnostic.png)

---

## Architecture Overview

| Component | v1 Baseline (`26.85M`) | v2 Released (`20.15M` — Winner) |
| :--- | :--- | :--- |
| **Frontend** | `Conv2dSubsampling` (`n_fft=400`, 50 Hz, `d0=192`) | `Conv2dSubsampling` (`n_fft=512`, 50 Hz, `d0=160`) |
| **U-Net Stages** | `ds=[1,2,4,8,4,2]`, `dims=[192,256,256,320,256,256]`, `layers=[2,2,2,2,2,1]` | `ds=[1,2,4,8,4,2]`, `dims=[160,200,240,288,240,200]`, `layers=[2,2,2,3,2,2]` |
| **Attention Block** | Additive sinusoidal PE + manual MHA | `nn.MultiheadAttention` + **Non-Linear Attention (NLA)** weight reuse |
| **Normalization & Act** | FP32 `BiasNorm`, `SwooshL` / `SwooshR` | FP32 `BiasNorm` (`autocast(enabled=False)`), `SwooshL` / `SwooshR` |
| **Output Resolution** | **25 Hz** (`40 ms/frame`) via Stage 5 + Stage 0 skip | **50 Hz** (`20 ms/frame`) via linear interpolation fusion across all 6 stages |
| **Loss Function** | CR-CTC (`0.5*(CTC_1+CTC_2) + 0.20*SymKL`, dual SpecAugment) | CR-CTC (`0.5*(CTC_1+CTC_2) + 0.20*SymKL`, ratio-capped SpecAugment) |
| **Vocabulary & Decoder** | 29-class ASCII CTC + Greedy / `difflib` snap | 29-class ASCII CTC + **`pyctcdecode` Beam-25 + 45k unigram lexicon** |

---

## Unified Evaluation Results (v1 vs v2)

All splits below were evaluated identically in `torch.inference_mode()` using each checkpoint's exact feature extractor (`best_wer_model.pt` @ step `108,750` for v1; `best_wer_model.pt` @ step `76,000` for v2):

| Benchmark Split | Utterances | v1 Greedy WER / CER | v2 Greedy WER / CER | **v2 Beam-25 + Lexicon WER / CER** | Relative WER Gain |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LibriSpeech `dev-clean`** | 2,513 | 29.47% / 9.38% | 12.83% / 3.90% | **12.23% / 3.75%** | **-58.5%** |
| **LibriSpeech `test-clean`** | 2,382 | 29.42% / 9.33% | 12.79% / 3.93% | **12.27% / 3.78%** | **-58.3%** |
| **LibriSpeech `dev-other`** | 2,718 | 49.00% / 20.00% | 24.73% / 9.27% | **23.78% / 8.96%** | **-51.5%** |
| **LibriSpeech `test-other`** | 2,768 | 50.37% / 20.58% | 25.68% / 9.60% | **24.67% / 9.24%** | **-51.0%** |
| **`WillHeld/india_accent_cv`** | 250 | 59.52% / 23.21% | 53.59% / 24.26% | **52.91% / 23.46%** | **-11.1%** |

**Inference Speed (92.22s held-out `test-clean`, warmed up):**
- **CPU Greedy**: `0.00950` RTF (**105.3x real-time**) | **CPU Beam-25 + Lexicon**: `0.01277` RTF (**78.3x real-time**)
- **RTX 3060 GPU Greedy**: `0.00559` RTF (**178.8x real-time**) | **GPU Beam-25 + Lexicon**: `0.00861` RTF (**116.1x real-time**)

---

## Quickstart Inference

### 1. Clone & Install
```bash
git clone https://github.com/Jaya325/zipformer-asr.git
cd zipformer-asr
pip install -r requirements.txt
```

### 2. Download Checkpoint from Hugging Face
```bash
python3 -c "from huggingface_hub import hf_hub_download; hf_hub_download('JaiJaya/zipformer-asr', 'best_wer_model.pt', local_dir='weights')"
```

### 3. Transcribe Audio (CLI or Gradio)
```bash
# Single-file transcription on CPU (Beam-25 + 45k lexicon)
python3 infer.py --audio path/to/speech.wav --checkpoint weights/best_wer_model.pt --device cpu

# Launch local Gradio demo
python3 infer.py --gradio --checkpoint weights/best_wer_model.pt --device cpu --port 7860
```

---

## Dataset & Reproducibility

Training streams Hugging Face Parquet shards on the fly (`src/streaming_dataset.py`) across 4 prefetch workers with speed perturbation (`0.9x–1.1x`), VTLP (`0.90–1.10`), and ratio-capped SpecAugment (`max_time_mask_ratio=0.22`):

- **Core English**: `openslr/librispeech_asr` (`train.clean.100`, `train.clean.360`, `train.other.500`)
- **Indian & L2 Accented English**: `warisqr007/GAPS` (`indictts`, `l2arctic`), `warisqr007/GAPS-nptel`
- **Conversational / Financial**: `edinburghcstr/ami` (`ihm/train`), `distil-whisper/earnings21`

```bash
# Dry-run 10x1500x80 BF16 forward/backward memory check
python3 train.py --config configs/zipformer_crctc_1000h.yaml --dry-run

# Train from scratch (requires local manifests in data/manifests/ for validation)
python3 train.py --config configs/zipformer_crctc_1000h.yaml
```

---

## Experimental Findings & Why We Pivoted to Whisper

Even after v2 solved v1's 25 Hz word-merging (`faleapossles` → `false possles`) and segfault instability (`20+` restarts → `0`), we terminated Zipformer training at Step `76,231` and pivoted to an autoregressive Whisper-Tiny Encoder-Decoder for four concrete engineering reasons:

1. **Noisy & Indian-Accented Ceiling**: Unified evaluation exposed **24.67% WER on `test-other`** and **52.91% WER on `WillHeld/india_accent_cv`**. Post-mortem auditing uncovered three pipeline bottlenecks in v2: (a) `data/noise_rir` pointed to an empty directory (`self.noise_bank = []`, giving 0% real noise augmentation), (b) `discover_all_parquet_shards()` ignored YAML source weights and matched both `all/` and `clean/other` subfolders in LibriSpeech (duplicating it to 252 shards), and (c) replacing v1's sinusoidal PE with `nn.MultiheadAttention` removed explicit positional encoding from attention.
2. **Validation Subset Illusion**: v2's `run_validation` broke out at `max_batches=50` (800 `dev-clean` utterances, 0 `dev-other`), reporting an optimistic `11.57%` WER while real `test-other` remained `24.67%`.
3. **CTC Conditional Independence & Homophones**: Frame-wise CTC + a unigram lexicon lacks sentence-level semantic conditioning. On `dev-clean` (`1462-170145-0001`), v2 persistently predicted `"old fashioned guilt mirror"` instead of `"gilt mirror"` right up to Step `76,000`.
4. **29-Class ASCII Lock-In**: Hardcoding `<blank>, ' ', a-z, '` blocks zero-change transfer to Indic scripts (Telugu/Hindi), whereas Whisper's 51,865 multilingual byte-level BPE vocabulary + cross-attention enabled direct multilingual fine-tuning.

---

## License

Released under the [Apache-2.0 License](LICENSE).
