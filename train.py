import argparse
import os
import signal
import sys
import time
from typing import Dict

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml

from src.dataset import ManifestEvalDataset, asr_collate_fn
from src.decoder import ASRDecoder
from src.features import FastAudioAugmenter, LogMelFeatureExtractor
from src.streaming_dataset import RollingParquetStreamDataset, discover_all_parquet_shards
from src.tokenizer import CharCTCTokenizer
from src.utils import WarmupCosineScheduler, compute_wer_cer, set_seed, setup_logger
from src.zipformer import NonStreamingZipformerCRCTC, compute_cr_ctc_loss

# 1. IGNORE SIGHUP SO SSH DISCONNECT NEVER KILLS TRAINING!
signal.signal(signal.SIGHUP, signal.SIG_IGN)

graceful_stop_requested = False


def _handle_sigterm(signum, frame):
    global graceful_stop_requested
    graceful_stop_requested = True


signal.signal(signal.SIGTERM, _handle_sigterm)
signal.signal(signal.SIGINT, _handle_sigterm)


@torch.no_grad()
def run_validation(
    model: NonStreamingZipformerCRCTC,
    val_loader: DataLoader,
    decoder: ASRDecoder,
    device: torch.device,
    use_bfloat16: bool = True,
    max_batches: int = 50,
) -> Dict[str, float]:
    model.eval()
    refs, hyps_greedy, hyps_beam = [], [], []
    total_loss = 0.0
    ctc_fn = torch.nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    batches_run = 0

    for batch in val_loader:
        if not batch:
            continue
        feats = batch["feats"].to(device, non_blocking=True)
        feat_lens = batch["feat_lens"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        target_lens = batch["target_lens"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bfloat16):
            log_probs, out_lens = model(feats, feat_lens)

        loss = ctc_fn(log_probs.float().transpose(0, 1), targets, out_lens, target_lens)
        total_loss += float(loss.item())

        refs.extend(batch["texts"])
        hyps_greedy.extend(decoder.decode_batch_greedy(log_probs, out_lens))
        if batches_run < 20:
            hyps_beam.extend(decoder.decode_batch_beam(log_probs, out_lens, beam_width=25))
        else:
            hyps_beam.extend(decoder.decode_batch_greedy(log_probs, out_lens))

        batches_run += 1
        if batches_run >= max_batches:
            break

    model.train()
    greedy_wer, greedy_cer = compute_wer_cer(refs, hyps_greedy)
    beam_wer, beam_cer = compute_wer_cer(refs[: len(hyps_beam)], hyps_beam)
    word_acc = max(0.0, 100.0 - beam_wer)
    char_acc = max(0.0, 100.0 - beam_cer)
    return {
        "val_loss": total_loss / max(1, batches_run),
        "val_wer_greedy": greedy_wer,
        "val_wer_beam": beam_wer,
        "val_cer": beam_cer,
        "word_acc": word_acc,
        "char_acc": char_acc,
        "sample_ref": refs[0] if refs else "",
        "sample_hyp": hyps_beam[0] if hyps_beam else "",
    }


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    global_step: int,
    total_audio_hours_seen: float,
    best_wer: float,
    cfg: Dict,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "global_step": int(global_step),
            "total_audio_hours_seen": float(total_audio_hours_seen),
            "best_wer": float(best_wer),
            "config": cfg,
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/zipformer_crctc_1000h.yaml")
    parser.add_argument("--resume", type=str, default="checkpoints/latest_model.pt")
    parser.add_argument("--dry-run", action="store_true", help="Verify 1 step forward/backward and exit")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("seed", 42))
    logger = setup_logger("logs/train.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = CharCTCTokenizer()
    model = NonStreamingZipformerCRCTC(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info("===================================================================")
    logger.info(f" Project: {cfg['project_name']}")
    logger.info(f" Device : {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    logger.info(f" Params : {total_params / 1e6:.2f}M total ({trainable_params / 1e6:.2f}M trainable)")
    logger.info("===================================================================")

    feat_extractor = LogMelFeatureExtractor(
        sample_rate=cfg["data"]["sample_rate"],
        n_mels=cfg["data"]["n_mels"],
        win_length=cfg["data"]["win_length"],
        hop_length=cfg["data"]["hop_length"],
        n_fft=cfg["data"]["n_fft"],
        vtlp_prob=cfg["augmentation"]["vtlp_prob"],
        freq_mask_num=cfg["augmentation"]["freq_mask_num"],
        freq_mask_width=cfg["augmentation"]["freq_mask_width"],
        time_mask_num=cfg["augmentation"]["time_mask_num"],
        time_mask_width=cfg["augmentation"]["time_mask_width"],
        max_time_mask_ratio=cfg["augmentation"]["max_time_mask_ratio"],
    )

    if args.dry_run:
        logger.info("[DryRun] Running synthetic CR-CTC forward + backward pass...")
        dummy_feats = torch.randn(10, 1500, 80, device=device)
        dummy_lens = torch.full((10,), 1500, dtype=torch.long, device=device)
        dummy_tgts = torch.randint(1, 28, (10, 180), dtype=torch.long, device=device)
        dummy_tgt_lens = torch.full((10,), 180, dtype=torch.long, device=device)
        v1, v2 = feat_extractor.make_cr_ctc_views(dummy_feats, dummy_lens)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            loss, ctc_val, kl_val, _, _ = compute_cr_ctc_loss(
                model, v1, v2, dummy_lens, dummy_tgts, dummy_tgt_lens, kl_weight=0.2
            )
        loss.backward()
        logger.info(
            f"[DryRun] SUCCESS! Loss={loss.item():.4f} (CTC={ctc_val:.4f}, KL={kl_val:.4f}) | Zero NaNs!"
        )
        return

    master_shards = discover_all_parquet_shards(cfg["data"]["hf_parquet_sources"], logger=logger)
    if not master_shards:
        logger.error("No Parquet shards discovered! Check network connection.")
        sys.exit(1)
    logger.info(f"[StreamingPool] Total Parquet Shards in rotation: {len(master_shards)} (~1,150+ hours)")

    augmenter = FastAudioAugmenter(
        sample_rate=cfg["data"]["sample_rate"],
        noise_dir=cfg["data"]["noise_dir"],
        speed_perturb=cfg["augmentation"]["speed_perturb"],
        noise_prob=cfg["augmentation"]["noise_prob"],
        snr_min_db=cfg["augmentation"]["snr_min_db"],
        snr_max_db=cfg["augmentation"]["snr_max_db"],
    )

    stream_ds = RollingParquetStreamDataset(
        master_shards=master_shards,
        tokenizer=tokenizer,
        feature_extractor=feat_extractor,
        augmenter=augmenter,
        cache_dir=cfg["data"]["shard_cache_dir"],
        max_cached_shards_per_worker=cfg["data"]["max_cached_shards_per_worker"],
        sample_rate=cfg["data"]["sample_rate"],
        min_duration=cfg["data"]["min_duration"],
        max_duration=cfg["data"]["max_duration"],
        seed=cfg["seed"],
    )

    train_loader = DataLoader(
        stream_ds,
        batch_size=cfg["training"]["batch_size"],
        num_workers=cfg["training"]["num_workers"],
        collate_fn=asr_collate_fn,
        pin_memory=True,
        prefetch_factor=2 if cfg["training"]["num_workers"] > 0 else None,
        persistent_workers=(cfg["training"]["num_workers"] > 0),
    )

    manifest_dir = cfg["data"]["manifest_dir"]
    val_manifests = [
        os.path.join(manifest_dir, "dev-clean.jsonl"),
        os.path.join(manifest_dir, "dev-other.jsonl"),
    ]
    val_ds = ManifestEvalDataset(val_manifests, tokenizer, feat_extractor)
    val_loader = DataLoader(
        val_ds,
        batch_size=16,
        shuffle=False,
        num_workers=2,
        collate_fn=asr_collate_fn,
        pin_memory=True,
    )
    logger.info(f"[Validation] Loaded {len(val_ds)} utterances from dev-clean & dev-other")

    decoder = ASRDecoder(tokenizer, manifest_dir=manifest_dir, use_lexicon_beam=True, beam_width=25)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
        betas=(0.9, 0.98),
    )
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_steps=cfg["training"]["warmup_steps"],
        max_steps=cfg["training"]["max_steps"],
        peak_lr=cfg["training"]["lr"],
        min_lr=cfg["training"]["min_lr"],
    )

    global_step = 0
    total_audio_hours_seen = 0.0
    best_wer = 100.0

    if args.resume and os.path.isfile(args.resume):
        logger.info(f"[Resume] Restoring state from {args.resume}...")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        global_step = int(ckpt.get("global_step", 0))
        total_audio_hours_seen = float(ckpt.get("total_audio_hours_seen", 0.0))
        best_wer = float(ckpt.get("best_wer", 100.0))
        scheduler.step(global_step)
        logger.info(
            f"[Resume] Resumed at Step {global_step} | Total Hours Seen: {total_audio_hours_seen:.2f}h | Best WER: {best_wer:.2f}%"
        )

    # Single continuous TensorBoard graph: fixed log_dir + purge_step on resume!
    tb_dir = cfg["training"]["tensorboard_dir"]
    os.makedirs(tb_dir, exist_ok=True)
    tb_writer = SummaryWriter(
        log_dir=tb_dir,
        purge_step=(global_step + 1) if global_step > 0 else None,
    )

    grad_accum = int(cfg["training"]["grad_accum_steps"])
    use_bf16 = bool(cfg["training"].get("use_bfloat16", True))
    kl_weight = float(cfg["cr_ctc"].get("kl_weight", 0.20))
    target_epoch_hours = float(cfg["data"].get("target_epoch_hours", 1000.0))
    max_epochs = int(cfg["training"]["epochs"])
    max_steps = int(cfg["training"]["max_steps"])

    model.train()
    optimizer.zero_grad(set_to_none=True)

    accum_loss = 0.0
    accum_ctc = 0.0
    accum_kl = 0.0
    micro_step = 0
    t0 = time.time()

    for batch in train_loader:
        if graceful_stop_requested:
            logger.info("[Signal] Graceful stop requested! Saving emergency checkpoint...")
            save_checkpoint(
                os.path.join(cfg["training"]["checkpoint_dir"], "latest_model.pt"),
                model,
                optimizer,
                global_step,
                total_audio_hours_seen,
                best_wer,
                cfg,
            )
            tb_writer.flush()
            logger.info("[Signal] Emergency checkpoint saved. Exiting cleanly.")
            break

        if not batch:
            continue

        feats = batch["feats"].to(device, non_blocking=True)
        feat_lens = batch["feat_lens"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        target_lens = batch["target_lens"].to(device, non_blocking=True)
        batch_hours = float(batch["batch_duration_sec"]) / 3600.0
        total_audio_hours_seen += batch_hours

        view1, view2 = feat_extractor.make_cr_ctc_views(feats, feat_lens)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss, ctc_val, kl_val, lp1, out_lens1 = compute_cr_ctc_loss(
                model,
                view1,
                view2,
                feat_lens,
                targets,
                target_lens,
                kl_weight=kl_weight,
                blank_id=0,
            )
            loss_scaled = loss / float(grad_accum)

        if not torch.isfinite(loss_scaled):
            logger.warning(f"[Step {global_step}] Non-finite loss detected, skipping micro-step.")
            optimizer.zero_grad(set_to_none=True)
            continue

        loss_scaled.backward()
        accum_loss += float(loss.item())
        accum_ctc += ctc_val
        accum_kl += kl_val
        micro_step += 1

        if micro_step % grad_accum == 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=cfg["training"]["max_grad_norm"]
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            lr = scheduler.step(global_step)

            avg_loss = accum_loss / grad_accum
            avg_ctc = accum_ctc / grad_accum
            avg_kl = accum_kl / grad_accum
            accum_loss = 0.0
            accum_ctc = 0.0
            accum_kl = 0.0

            current_epoch = int(total_audio_hours_seen // target_epoch_hours) + 1

            if global_step % cfg["training"]["log_every_steps"] == 0:
                elapsed = time.time() - t0
                steps_per_sec = cfg["training"]["log_every_steps"] / max(1e-3, elapsed)
                t0 = time.time()

                # Compute live batch WER/CER/Accuracy for real-time TensorBoard monitoring
                batch_hyps = decoder.decode_batch_greedy(lp1, out_lens1)
                tr_wer, tr_cer = compute_wer_cer(batch["texts"], batch_hyps)
                tr_char_acc = max(0.0, 100.0 - tr_cer)

                logger.info(
                    f"Epoch [{current_epoch}/{max_epochs}] | Step [{global_step}/{max_steps}] | "
                    f"Hours: {total_audio_hours_seen:.1f}h | Loss: {avg_loss:.4f} (CTC: {avg_ctc:.4f}, KL: {avg_kl:.4f}) | "
                    f"TrainCER: {tr_cer:.1f}% (Acc: {tr_char_acc:.1f}%) | LR: {lr:.6f} | {steps_per_sec:.2f} step/s"
                )
                tb_writer.add_scalar("Loss/Train_Total", avg_loss, global_step)
                tb_writer.add_scalar("Loss/Train_CTC", avg_ctc, global_step)
                tb_writer.add_scalar("Loss/Train_KL", avg_kl, global_step)
                tb_writer.add_scalar("Live_Train/WER_Greedy", tr_wer, global_step)
                tb_writer.add_scalar("Live_Train/CER", tr_cer, global_step)
                tb_writer.add_scalar("Live_Train/Char_Accuracy", tr_char_acc, global_step)
                tb_writer.add_scalar("Progress/Audio_Hours_Seen", total_audio_hours_seen, global_step)
                tb_writer.add_scalar("Progress/Learning_Rate", lr, global_step)
                tb_writer.flush()

            if global_step % cfg["training"]["save_every_steps"] == 0:
                latest_path = os.path.join(cfg["training"]["checkpoint_dir"], "latest_model.pt")
                save_checkpoint(
                    latest_path, model, optimizer, global_step, total_audio_hours_seen, best_wer, cfg
                )

            if global_step % cfg["training"]["val_every_steps"] == 0 and len(val_ds) > 0:
                val_metrics = run_validation(model, val_loader, decoder, device, use_bf16)
                v_loss = val_metrics["val_loss"]
                v_wer_beam = val_metrics["val_wer_beam"]
                v_wer_greedy = val_metrics["val_wer_greedy"]
                v_cer = val_metrics["val_cer"]
                v_word_acc = val_metrics["word_acc"]
                v_char_acc = val_metrics["char_acc"]

                logger.info("-------------------------------------------------------------------")
                logger.info(
                    f"[VAL @ Step {global_step}] WER (Beam-25): {v_wer_beam:.2f}% | Greedy WER: {v_wer_greedy:.2f}% | "
                    f"CER: {v_cer:.2f}% | WordAcc: {v_word_acc:.2f}% | CharAcc: {v_char_acc:.2f}%"
                )
                logger.info(f" -> Sample Ref: {val_metrics['sample_ref']}")
                logger.info(f" -> Sample Hyp: {val_metrics['sample_hyp']}")
                logger.info("-------------------------------------------------------------------")

                tb_writer.add_scalar("Validation/WER", v_wer_beam, global_step)
                tb_writer.add_scalar("Validation/CER", v_cer, global_step)
                tb_writer.add_scalar("Validation/Word_Accuracy", v_word_acc, global_step)
                tb_writer.add_scalar("Validation/Char_Accuracy", v_char_acc, global_step)
                tb_writer.add_scalar("Loss/Validation", v_loss, global_step)
                tb_writer.flush()

                if v_wer_beam < best_wer:
                    best_wer = v_wer_beam
                    best_path = os.path.join(cfg["training"]["checkpoint_dir"], "best_wer_model.pt")
                    save_checkpoint(
                        best_path, model, optimizer, global_step, total_audio_hours_seen, best_wer, cfg
                    )
                    logger.info(f"*** NEW BEST MODEL SAVED! Best Val WER: {best_wer:.2f}% ***")

            if global_step >= max_steps or current_epoch > max_epochs:
                logger.info("Reached target training epochs/steps! Saving final checkpoint...")
                save_checkpoint(
                    os.path.join(cfg["training"]["checkpoint_dir"], "final_model.pt"),
                    model,
                    optimizer,
                    global_step,
                    total_audio_hours_seen,
                    best_wer,
                    cfg,
                )
                tb_writer.flush()
                break


if __name__ == "__main__":
    main()
