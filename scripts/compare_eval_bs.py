"""Ejecutar desde la raíz de RNADiffusion con python scripts/compare_bs16_bs32.py."""
import argparse
import sys
import tempfile
import time
import traceback
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch as tr

ROOT = Path(__file__).resolve().parent
if ROOT.name == "scripts":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.ensemble import SequenceEnsemble
from src.experiment import generate_ensemble_samples
from src.run_io import RunIO


DEFAULT_RUN = ROOT / "logs/ArchiveII_simfold_weighted_unet_k5_2bot_v3/sim60/2/t10"
NUM_SAMPLES = 16
BATCH_SIZES = (1, 4, 16, 32)
REFERENCE_BS = 16
CONSENSUS_SIZES = (1, 7, 16)


def generate(run, config, output, bs):
    folder = output / f"bs{bs}"
    if tr.cuda.is_available():
        tr.cuda.synchronize()
        tr.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    generate_ensemble_samples(
        config=config,
        checkpoint=run.best_ckpt_path,
        samples_dir=folder,
        num_samples=NUM_SAMPLES,
        base_seed=config["ensemble"]["base_seed"],
        batch_size=bs,
    )
    if tr.cuda.is_available():
        tr.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = tr.cuda.max_memory_allocated() / 2**30 if tr.cuda.is_available() else None
    memory = f"{peak:.3f} GiB" if peak is not None else "N/D (CPU)"
    n = sum(1 for _ in folder.glob("*.pt"))
    rate = n * NUM_SAMPLES / seconds
    print(f"BS={bs}  {seconds:.2f} s", flush=True)
    return seconds, f"BS={bs}    {seconds:8.2f} s    {rate:8.2f} estructuras/s    VRAM pico {memory}"


def compare(output):
    folders = {bs: output / f"bs{bs}" for bs in BATCH_SIZES}
    files = {p.name for p in folders[REFERENCE_BS].glob("*.pt")}
    for bs, folder in folders.items():
        if not files or files != {p.name for p in folder.glob("*.pt")}:
            raise ValueError(f"Revisá los IDs de test de BS={bs}.")

    rows = []
    for name in sorted(files):
        ensembles = {bs: SequenceEnsemble(folder / name) for bs, folder in folders.items()}
        reference = ensembles[REFERENCE_BS]
        for bs, sample in ensembles.items():
            if sample.num_samples != NUM_SAMPLES:
                raise ValueError(f"Ensemble incompleto en {name}, BS={bs}")
            if sample.sample_seeds != reference.sample_seeds or not tr.equal(sample.target, reference.target):
                raise ValueError(f"Semillas o referencias distintas en {name}, BS={bs}")

        for kind in ("processed", "raw"):
            for k in CONSENSUS_SIZES:
                row = dict(id=Path(name).stem, length=reference.length, sample_type=kind, k=k)
                for bs, sample in ensembles.items():
                    row[f"f1_bs{bs}"] = sample.consensus_f1(slice(0, k), sample_type=kind)
                for bs in BATCH_SIZES:
                    if bs != REFERENCE_BS:
                        row[f"delta_bs{bs}"] = row[f"f1_bs{bs}"] - row[f"f1_bs{REFERENCE_BS}"]
                rows.append(row)

    return pd.DataFrame(rows)


def report(run, config, output, log):
    ensemble = config["ensemble"]
    seed = int(ensemble["base_seed"])
    device = tr.cuda.get_device_name() if tr.cuda.is_available() else "CPU"
    print("ArchiveII | sim60 | fold 2 | T=10 | test", file=log)
    print(f"Checkpoint  {run.best_ckpt_path}", file=log)
    print(f"Partición   {config['data']['partition_path']}", file=log)
    print(f"Equipo      {device} | PyTorch {tr.__version__}", file=log)
    print(f"Muestras por RNA  {NUM_SAMPLES} | semillas {seed} a {seed + NUM_SAMPLES - 1} "
          f"| umbral {ensemble['threshold']}", file=log)
    print("\nGENERACIÓN (incluye carga del modelo y escritura de muestras)", file=log)
    times = {}
    for bs in BATCH_SIZES:
        times[bs], line = generate(run, config, output, bs)
        print(line, file=log, flush=True)
    baseline = times[REFERENCE_BS]
    for bs, seconds in times.items():
        if bs != REFERENCE_BS:
            print(f"BS={bs} frente a BS={REFERENCE_BS}    aceleración {baseline / seconds:.3f}x"
                  f"    cambio de tiempo {seconds / baseline - 1:+.2%}", file=log)

    scores = compare(output)
    metrics = [col for col in scores if col.startswith(("f1_", "delta_"))]
    grouped = scores.groupby(["sample_type", "k"])
    summary = grouped[metrics].mean()
    summary.insert(0, "n", grouped.size())
    print(f"\nF1 MEDIO POR RNA | delta_bsX = F1(BS=X) - F1(BS={REFERENCE_BS})", file=log)
    print(f"K=1 usa la primera muestra (semilla {seed}).", file=log)
    print("Consenso por mayoría estricta de las primeras K muestras.", file=log)
    print("El batch puede cambiar el padding y el ruido asignado a cada RNA.", file=log)
    print(summary.reset_index().to_string(index=False, float_format="{:.6f}".format), file=log)
    print("\nF1 POR RNA", file=log)
    print(scores.to_string(index=False, float_format="{:.6f}".format), file=log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN,
                        help="Directorio de la corrida que contiene train/")
    parser.add_argument("--log", type=Path, default=ROOT / "compare_bs16_bs32.log",
                        help="Archivo del reporte. Cada ejecución agrega una sección.")
    parser.add_argument("--keep-ensembles", action="store_true",
                        help="Conservar también los cuatro ensembles en eval/best/")
    args = parser.parse_args()
    path = args.log.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Reporte en {path}", flush=True)
    with path.open("a", encoding="utf-8") as log:
        print("\n" + "=" * 76, file=log)
        print(f"Inicio  {datetime.now().astimezone().isoformat(timespec='seconds')}", file=log, flush=True)
        try:
            run_comparison(args, log)
        except Exception:
            print("\nCOMPARACIÓN INCOMPLETA", file=log)
            traceback.print_exc(file=log)
            raise
        print("\nCOMPARACIÓN COMPLETA", file=log)


def run_comparison(args, log):
    run = RunIO(args.run_dir.resolve())
    for path in (run.config_path, run.best_ckpt_path):
        if not path.is_file():
            raise FileNotFoundError(f"Falta {path}. Revisá --run-dir.")

    config = load_config(run.config_path)
    data = config["data"]
    for key in ("base_path", "partition_path"):
        data[key] = str(ROOT / data[key])
    if (int(data["fold"]) != 2 or int(config["model"]["timesteps"]) != 10
            or "sim60" not in data["partition_path"].lower()):
        raise ValueError("Se esperaba sim60, fold 2 y T=10. Revisá train/config.yaml.")

    with ExitStack() as stack:
        if args.keep_ensembles:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            output = run.best_eval_dir / f"compare_bs_{stamp}"
            output.mkdir(parents=True, exist_ok=False)
            print(f"Ensembles  {output}", file=log)
        else:
            temp = stack.enter_context(tempfile.TemporaryDirectory(dir=args.log.resolve().parent))
            output = Path(temp)
        report(run, config, output, log)


if __name__ == "__main__":
    main()
