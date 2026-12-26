"""Generate paired RNA ensembles on RNADiffusion's perf/diffusion branch.

Run from the repository root:
    python scripts/06_consensus_scaling.py --folds 0 1 2 7 --dry-run
    python scripts/06_consensus_scaling.py --folds 0 1 2 7
    python scripts/06_consensus_scaling.py --folds 0 --sims sim60 --checkpoints 299

Each row holds one draw before and after postprocessing. Both pair lists use
1-based i < j, exactly the part of the map evaluated by contact_f1_gpu.
Keep the hidden progress file next to the CSV to resume interrupted runs.
"""
import argparse
import csv
import fcntl
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
if ROOT.name == "scripts":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data import build_dataloader, mat2bp
from src.ensemble import SequenceEnsemble, save_ensemble_samples
from src.io import load_model_checkpoint
from src.run_io import RunIO

# EXPERIMENT = Path("logs/ArchiveII_simfold_weighted_adagn1_k5_unet")
EXPERIMENT = Path("logs/bpRNA_simfold_weighted_adagn1_unet_k5")
SIMS = [f"sim{s}" for s in range(40, 100, 10)]
# N_SAMPLES = 100
N_SAMPLES = 30
BATCH_SIZE = 16
HEADER = ["sim", "fold", "epoch", "split", "id", "sample_id", "seed",
          "raw_bp", "processed_bp"]


def checkpoints(args):
    jobs = {}
    for fold in sorted(set(args.folds)):
        for sim in sorted(set(args.sims)):
            run = RunIO(args.experiment / sim / str(fold) / "t10")
            epochs = []
            for path in run.periodic_ckpt_dir.glob("*.ckpt"):
                epoch = run.checkpoint_epoch(path)
                if args.checkpoints and epoch not in args.checkpoints:
                    continue
                key = (epoch, fold, sim)
                if key in jobs:
                    raise ValueError(f"Duplicate checkpoint for {key} in {run.periodic_ckpt_dir}")
                jobs[key] = (run, path)
                epochs.append(epoch)
            if args.dry_run or not epochs:
                print(f"{sim} | fold {fold} | {len(epochs)} checkpoints | {sorted(epochs)}", flush=True)
    if not jobs:
        raise SystemExit("No matching periodic checkpoints. Check --experiment and --folds.")
    return jobs


def generate(run, checkpoint, split, fold, directory):
    config = load_config(run.config_path)
    if int(config["data"]["fold"]) != fold or int(config["model"]["timesteps"]) != 10:
        raise ValueError(f"Unexpected fold or timestep count in {run.config_path}")
    ensemble = config["ensemble"]
    first = int(ensemble["base_seed"])
    seeds = list(range(first, first + N_SAMPLES))
    threshold = float(ensemble["threshold"])

    loader = build_dataloader(config, partition=split, batch_size=BATCH_SIZE, shuffle=False)
    model = load_model_checkpoint(config, checkpoint, eval_mode=True)
    save_ensemble_samples(model=model, loader=loader, output_dir=directory,
                          sample_seeds=seeds, threshold=threshold)
    files = sorted(Path(directory).glob("*.pt"))
    if not files or len(files) != len(loader.dataset):
        raise ValueError(f"Incomplete ensemble in {directory}")
    return files, seeds, threshold


def write_pairs(writer, files, seeds, threshold, sim, fold, epoch, split):
    for path in tqdm(files, desc="Writing CSV", unit="RNA", dynamic_ncols=True, leave=False):
        ensemble = SequenceEnsemble(path)
        raw = ensemble.get_samples("raw")
        processed = ensemble.get_samples("processed")
        if ensemble.sample_seeds != seeds or len(raw) != len(seeds) or len(processed) != len(seeds):
            raise ValueError(f"Unexpected sample count or seed order in {path}")
        for i, seed in enumerate(seeds):
            writer.writerow([sim, fold, epoch, split, ensemble.data["id"], i, seed,
                             mat2bp(raw[i]), mat2bp(processed[i])])


def commit(file, progress, done):
    # Commit only complete checkpoints. A crash can leave an uncommitted CSV tail.
    file.flush()
    os.fsync(file.fileno())
    state = {"offset": os.fstat(file.fileno()).st_size, "done": sorted(done)}
    temp = progress.with_suffix(".tmp")
    temp.write_text(json.dumps(state))
    temp.replace(progress)


def run_sweep(args, jobs, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    progress = output.with_name(f".{output.stem}.progress.json")
    with output.open("a+", encoding="utf-8", newline="") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        writer = csv.writer(file)
        if progress.exists():
            state = json.loads(progress.read_text())
            if output.stat().st_size < state["offset"]:
                raise ValueError(f"CSV shorter than recorded in {progress}")
            file.truncate(state["offset"])
            done = {tuple(key) for key in state["done"]}
        else:
            if output.stat().st_size:
                raise FileExistsError(f"Existing CSV without progress file: {output}")
            done = set()
            writer.writerow(HEADER)
            commit(file, progress, done)

        pending = sorted(jobs.keys() - done)
        skipped = len(jobs) - len(pending)
        print(f"{skipped} already saved | {len(pending)} pending", flush=True)
        if not pending:
            return

        failed = []
        start = perf_counter()
        with tqdm(total=len(jobs), initial=skipped, unit="ckpt",
                  dynamic_ncols=True, smoothing=0, miniters=1, mininterval=0,
                  bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed} elapsed, ETA {remaining}, {rate_fmt}]") as bar:
            for i, key in enumerate(pending, 1):
                epoch, fold, sim = key
                run, checkpoint = jobs[key]
                label = f"{sim} | fold {fold} | epoch {epoch:03d}"
                bar.set_description_str(label)
                offset = output.stat().st_size
                t0 = perf_counter()
                try:
                    with TemporaryDirectory(dir=output.parent) as directory:
                        files, seeds, threshold = generate(run, checkpoint, args.split, fold, directory)
                        t1 = perf_counter()
                        write_pairs(writer, files, seeds, threshold, sim, fold, epoch, args.split)
                except Exception as error:
                    file.flush()
                    file.truncate(offset)
                    failed.append(key)
                    bar.update()
                    tqdm.write(f"Failed {checkpoint} after {perf_counter()-t0:.1f}s: {error}", file=sys.stderr)
                    continue
                done.add(key)
                commit(file, progress, done)
                now = perf_counter()
                bar.update()
                remaining = (len(pending) - i) * (now - start) / i
                finish = datetime.now() + timedelta(seconds=remaining)
                tqdm.write(f"{label} | {len(files)*len(seeds)} samples | load + generation {t1-t0:.1f}s "
                           f"| CSV + cleanup {now-t1:.1f}s | total {now-t0:.1f}s "
                           f"| est. finish {finish:%Y-%m-%d %H:%M:%S}", file=sys.stderr)

        elapsed = perf_counter() - start
        tqdm.write(f"Session: {tqdm.format_interval(elapsed)} | "
                   f"{len(pending)-len(failed)} saved | {len(failed)} failed | {skipped} skipped")
        if failed:
            raise SystemExit(f"Retry the same command for failed checkpoints: {failed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=EXPERIMENT)
    parser.add_argument("--folds", nargs="+", type=int, required=True)
    parser.add_argument("--sims", nargs="+", choices=SIMS, default=SIMS)
    parser.add_argument("--checkpoints", "--epochs", type=int, nargs="+", help="Default: all periodic epochs")
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)  # Saved data paths are relative to the repository.
    output = args.experiment / "consensus_scaling" / args.split / "generated_ensemble.csv"
    print("Reading checkpoint epochs...", flush=True)
    jobs = checkpoints(args)
    print(f"{len(jobs)} checkpoints | {args.split} | {output}", flush=True)
    if not args.dry_run:
        run_sweep(args, jobs, output)


if __name__ == "__main__":
    main()
