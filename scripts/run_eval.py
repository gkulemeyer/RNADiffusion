#!/usr/bin/env python
"""Same ensemble inference as the test evaluation (src.experiment.evaluate_checkpoint),
but on the `valid` partition. Outputs go to <run>/eval_valid/{best,periodic/epoch_XXX}.
"""
from __future__ import annotations

import copy
import os
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)  # configs store relative data paths

import torch as tr

from src.config import load_config
from src.data import build_dataloader
from src.ensemble import export_db_ensemble, save_ensemble_samples
from src.experiment import evaluate_ensemble_samples
from src.io import configure_logger, load_model_checkpoint, write_samples_metadata
from src.run_io import RunIO

# ------------------------------------------------------------
# setup
# ------------------------------------------------------------
# glob(s) relative to repo root; each match is a run dir containing train/config.yaml
RUN_GLOBS = [f"logs/ArchiveII_simfold_weighted_adagn1_k5_unet/sim*/{i}/t10"
                for i in range(0, 1)]
PARTITION = "valid"
EVAL_DIRNAME = "eval_valid"
EVAL_BEST = False
EVAL_PERIODIC = True
SKIP_EXISTING = True
KEEP_SAMPLES = False
RETRY_ON_OOM = True


# ------------------------------------------------------------
# helpers
# ------------------------------------------------------------
def find_runs():
    runs = []
    for pattern in RUN_GLOBS:
        for path in sorted(REPO_ROOT.glob(pattern)):
            if (path / "train" / "config.yaml").is_file():
                runs.append(RunIO(path))
    return runs


def eval_on_partition(config, checkpoint, output_dir, logger):
    """Mirror of evaluate_checkpoint_ensemble with the partition swapped."""
    ens_cfg = config["ensemble"]
    output_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = output_dir / "samples"
    shutil.rmtree(samples_dir, ignore_errors=True)
    samples_dir.mkdir(parents=True)

    num_samples = int(ens_cfg["num_samples"])
    base_seed = int(ens_cfg["base_seed"])
    threshold = float(ens_cfg["threshold"])
    sample_seeds = [base_seed + i for i in range(num_samples)]

    model = load_model_checkpoint(config, checkpoint, eval_mode=True)
    loader = build_dataloader(config, partition=PARTITION, shuffle=False)
    logger.info("partition=%s n_seqs=%d ckpt=%s device=%s",
                PARTITION, len(loader.dataset), checkpoint, next(model.parameters()).device)

    t0 = time.perf_counter()
    save_ensemble_samples(model, loader, samples_dir, sample_seeds, threshold)
    dt = time.perf_counter() - t0
    logger.info("Timing: samples_generation_time=%.2fs (%.2f min), num_samples=%d, checkpoint=%s",
                dt, dt / 60, num_samples, Path(checkpoint).stem)

    write_samples_metadata(
        samples_dir=samples_dir,
        checkpoint_path=checkpoint,
        checkpoint_epoch=RunIO.checkpoint_epoch(checkpoint),
        num_samples=num_samples,
        base_seed=base_seed,
        sample_seeds=sample_seeds,
        threshold=threshold,
    )

    for sample_type in ("raw", "processed"):
        evaluate_ensemble_samples(
            samples_dir=samples_dir,
            output_path=output_dir / f"{sample_type}_ensemble_metrics.csv",
            trials=ens_cfg["trials"],
            consensus_sizes=ens_cfg["consensus_sizes"],
            seed=ens_cfg["base_seed"],
            metadata_path=output_dir / "ensemble_metadata.yaml",
            get_best_and_worst=ens_cfg["get_best_and_worst"],
            sample_type=sample_type,
        )

    export_db_ensemble(samples_dir=samples_dir, output_csv=output_dir / "generated_ensemble.csv")

    if not KEEP_SAMPLES:
        shutil.rmtree(samples_dir, ignore_errors=True)
    del model
    if tr.cuda.is_available():
        tr.cuda.empty_cache()
    logger.info("Evaluation done -> %s", output_dir)


def evaluate(config, checkpoint, output_dir):
    output_dir = Path(output_dir)
    if SKIP_EXISTING and (output_dir / "processed_ensemble_stats.csv").exists():
        print(f"[SKIP] {output_dir}")
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logger(output_dir / "eval.log")
    try:
        eval_on_partition(config, checkpoint, output_dir, logger)
    except tr.cuda.OutOfMemoryError:
        if not RETRY_ON_OOM:
            raise
        print("[OOM] retrying with batch size 1")
        tr.cuda.empty_cache()
        config = copy.deepcopy(config)
        config["training"]["batch_size"] = 1
        eval_on_partition(config, checkpoint, output_dir, logger)


# ------------------------------------------------------------
# main
# ------------------------------------------------------------
def main():
    runs = find_runs()
    print(f"Found {len(runs)} runs")
    for i, run in enumerate(runs, start=1):
        print(f"\n[{i}/{len(runs)}] {run.root}")
        config = load_config(run.config_path)
        eval_root = run.root / EVAL_DIRNAME

        jobs = []
        if EVAL_PERIODIC:
            for ckpt in run.periodic_checkpoints():
                jobs.append((ckpt, eval_root / "periodic" / f"epoch_{run.checkpoint_epoch(ckpt):03d}"))
        if EVAL_BEST:
            if run.best_ckpt_path.exists():
                jobs.append((run.best_ckpt_path, eval_root / "best"))
            else:
                print(f"[WARN] missing {run.best_ckpt_path}")

        for ckpt, out_dir in jobs:
            print(f"  {ckpt.relative_to(run.root)} -> {out_dir.relative_to(run.root)}")
            evaluate(config, ckpt, out_dir)


if __name__ == "__main__":
    main()
