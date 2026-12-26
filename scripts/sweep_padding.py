"""Barrido de padding mínimo con ruido pareado para RNADiffusion (perf/diffusion).

Desde la raíz del repo: python scripts/sweep_padding.py
"""
import argparse
import hashlib
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch as tr
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
if ROOT.name == "scripts":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data import build_dataloader
from src.embeddings import OneHotEmbedding
from src.ensemble import process_sample
from src.metrics import contact_f1_gpu
from src.io import load_model_checkpoint
from src.run_io import RunIO


RUN = ROOT / "logs/ArchiveII_simfold_weighted_unet_k5_2bot_v3/sim60/2/t10"
K_VALUES = (1, 7, 16)
MIN_WIDTHS = (0, 128, 192, 256, 320, 384, 448, 512)


def rng_for(seq_id, seed, device):
    # Una secuencia de números aleatorios por RNA y miembro, independiente del batch.
    key = f"{seed}/{seq_id}".encode()
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return tr.Generator(device=device).manual_seed(int.from_bytes(digest, "little"))


def sample(model, condition, ids, lengths, seed, amp):
    """Replica p_sample_loop con ruido generado sólo sobre cada cuadrado válido."""
    device = condition.device
    width = condition.size(-1)
    rngs = [rng_for(seq_id, seed, device) for seq_id in ids]
    xt = tr.zeros((len(ids), width, width), device=device, dtype=tr.long)
    for i, (n, rng) in enumerate(zip(lengths, rngs)):
        xt[i, :n, :n] = tr.randint(model.num_classes, (n, n), generator=rng, device=device)

    for step in reversed(range(model.time_steps)):
        t = tr.full((len(ids),), step, dtype=tr.long, device=device)
        with tr.autocast("cuda", dtype=tr.float16, enabled=amp):
            posterior, logits = model.pred_p_xt_1_from_xt(
                xt, t, condition, lengths=None, return_logits=True
            )

        # Misma normalización y Gumbel-Max de src/diffusion.py, en FP32.
        probs = posterior.float().clamp_min(1e-30)
        log_probs = (probs / (probs.sum(dim=1, keepdim=True) + 1e-8)).log()
        for i, (n, rng) in enumerate(zip(lengths, rngs)):
            uniform = tr.rand((model.num_classes, n, n), generator=rng, device=device)
            noise = -tr.log(-tr.log(uniform + 1e-30) + 1e-30)
            xt[i, :n, :n] = (log_probs[i, :, :n, :n] + noise).argmax(dim=0)
        # El exterior del cuadrado válido sigue en clase 0, igual que en el sampler.
    return xt, logits.float()


@tr.inference_mode()
def score_rna(model, batch, minimum, seeds, threshold, amp):
    device = next(model.parameters()).device
    n = batch["length"][0]
    embedding = batch["embedding"].to(device)
    dynamic = embedding.size(-1)
    width = max(dynamic, minimum)
    if width > dynamic:
        embedding = F.pad(embedding, (0, width - dynamic))
    condition = OneHotEmbedding.outer_emb(embedding)
    target = batch["contact_oh"][0, :, :n, :n].argmax(dim=0).to(device)
    raw_votes = tr.zeros_like(target, dtype=tr.int32)
    processed_votes = tr.zeros_like(raw_votes)
    row = dict(id=batch["id"][0], length=n, Lmin=minimum, width=width, changed=width > dynamic)
    predictions = []
    for k, seed in enumerate(seeds, start=1):
        xt, logits = sample(model, condition, batch["id"], batch["length"], seed, amp)
        raw = xt[0, :n, :n]
        processed = process_sample(raw, logits[0, :, :n, :n], threshold)
        raw_votes.add_(raw)
        processed_votes.add_(processed)
        if k in K_VALUES:
            # Mayoría estricta. En K=16 un empate de 8 a 8 queda en clase 0.
            predictions.extend([processed_votes > k // 2, raw_votes > k // 2])

    pred = tr.stack(predictions)
    scores = contact_f1_gpu(pred, target.expand_as(pred), reduce=False).tolist()
    for i, k in enumerate(K_VALUES):
        row[f"proc{k}"] = scores[2 * i]
        row[f"raw{k}"] = scores[2 * i + 1]
    return row


def write_report(rows, timings, log):
    scores = pd.DataFrame(rows)
    metrics = [f"{kind}{k}" for kind in ("proc", "raw") for k in K_VALUES]
    grouped = scores.groupby("Lmin")
    means = grouped[metrics].mean()
    changes = grouped.changed.sum()
    print("\nTABLA 1 | F1 medio por RNA y costo por condición", file=log)
    print("n_cambio cuenta RNA cuyo ancho aumentó frente al dinámico.", file=log)
    print("proc = processed. raw = mapa crudo. El número indica K.", file=log)
    table = pd.DataFrame(timings).set_index("Lmin")
    table.insert(0, "n_cambio", changes)
    table.insert(1, "ancho_medio", grouped.width.mean().round(1))
    table = table.join(means)
    print(table.to_string(float_format="{:.6f}".format, na_rep="N/D"), file=log)

    print("\nTABLA 2 | Diferencias de F1 processed en escala 0 a 1", file=log)
    print("vs0 = F1 actual menos dinámico. vs512 = F1 actual menos fijo a 512.", file=log)
    print("cambio = diferencia frente al dinámico solo en los RNA cuyo ancho aumentó.", file=log)
    deltas = pd.DataFrame(index=means.index)
    for k in K_VALUES:
        paired = scores.pivot(index="id", columns="Lmin", values=f"proc{k}")
        if paired.isna().any().any():
            raise ValueError("Faltan resultados para algún RNA.")
        diff = paired.sub(paired[0], axis=0)
        changed = scores.pivot(index="id", columns="Lmin", values="changed")
        deltas[f"K{k}_vs0"] = diff.mean()
        deltas[f"K{k}_vs512"] = paired.sub(paired[512], axis=0).mean()
        deltas[f"K{k}_cambio"] = diff.where(changed).mean()
    print(deltas.to_string(float_format="{:+.6f}".format, na_rep="N/D"), file=log)

    print("\nTABLA 3 | F1 processed por longitud real (nt) y K", file=log)
    bins = [0, 128, 256, 384, 512]
    labels = ["1-128", "129-256", "257-384", "385-512"]
    scores["nt"] = pd.cut(scores.length, bins=bins, labels=labels)
    for label, frame in scores.groupby("nt", observed=True):
        print(f"\n{label} nt | n={frame.id.nunique()}", file=log)
        by_length = frame.groupby("Lmin")[[f"proc{k}" for k in K_VALUES]].mean()
        print(by_length.to_string(float_format="{:.6f}".format), file=log)

    print("\nDETALLE POR RNA | width = ancho total en nt", file=log)
    detail = scores.sort_values(["length", "id", "Lmin"])
    print(detail[["id", "length", "Lmin", "width", *metrics]].to_string(
        index=False, float_format="{:.6f}".format), file=log)


def run_experiment(args, log):
    run = RunIO(args.run_dir.resolve())
    config = load_config(run.config_path)
    data = config["data"]
    for field in ("base_path", "partition_path"):
        data[field] = str(ROOT / data[field])
    if (int(data["fold"]) != 2 or int(config["model"]["timesteps"]) != 10
            or "sim60" not in data["partition_path"].lower()):
        raise ValueError("Se esperaba sim60, fold 2 y T=10. Revisá train/config.yaml.")

    model = load_model_checkpoint(config, run.best_ckpt_path, eval_mode=True)
    device = next(model.parameters()).device
    if args.amp and device.type != "cuda":
        raise RuntimeError("--amp requiere CUDA.")
    loader = build_dataloader(config, args.partition, batch_size=1, shuffle=False)
    ids = loader.dataset.ids
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("La partición está vacía o contiene IDs repetidos.")
    if max(map(len, loader.dataset.sequences)) > 512:
        raise ValueError("La partición contiene un RNA de más de 512 nt.")

    seed = int(config["ensemble"]["base_seed"])
    seeds = list(range(seed, seed + max(K_VALUES)))
    threshold = float(config["ensemble"]["threshold"])
    hardware = tr.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"ArchiveII | sim60 | fold 2 | T=10 | {args.partition} | BS=1 | n={len(ids)}", file=log)
    print(f"Checkpoint  {run.best_ckpt_path}\nPartición  {data['partition_path']}", file=log)
    print(f"{hardware} | PyTorch {tr.__version__} | AMP FP16={args.amp}", file=log)
    print(f"Semillas base {seed} a {seeds[-1]} | umbral {threshold}", file=log)
    print("Cada RNA comparte ruido inicial y Gumbel entre todos los anchos.", file=log)
    print("Ancho = max(4 * ceil(L/4), Lmin). Lmin=0 usa el padding dinámico.", file=log)
    print("K=1 usa la primera muestra. K=7 y 16 usan mayoría estricta de las primeras K.", file=log)
    print("Tiempo total por ancho con lectura, generación, postproceso y F1. Modelo ya cargado.",
          file=log, flush=True)

    rows, timings = [], []
    for minimum in MIN_WIDTHS:
        if device.type == "cuda":
            tr.cuda.synchronize(device)
            tr.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        current = []
        for batch in tqdm(loader, desc=f"Lmin={minimum}", leave=False):
            current.append(score_rna(model, batch, minimum, seeds, threshold, args.amp))
        if device.type == "cuda":
            tr.cuda.synchronize(device)
        seconds = time.perf_counter() - start
        peak = tr.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
        timings.append(dict(Lmin=minimum, seconds=round(seconds, 3),
                            samples_s=round(len(ids) * len(seeds) / seconds, 3),
                            VRAM_GiB=round(peak, 3) if peak is not None else "N/D"))
        rows.extend(current)
        means = pd.DataFrame(current)[["proc1", "proc7", "proc16"]].mean()
        line = f"Lmin={minimum:3d}    {seconds:8.2f} s    " + "    ".join(
            f"{name}={value:.6f}" for name, value in means.items())
        print(line, flush=True)
        print(line, file=log, flush=True)

    write_report(rows, timings, log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN, help="Carpeta que contiene train/")
    parser.add_argument("--log", type=Path, default=ROOT / "compare_padding.log")
    parser.add_argument("--partition", choices=["valid", "test"], default="valid")
    parser.add_argument("--amp", action="store_true", help="Activar AMP FP16 en CUDA")
    args = parser.parse_args()
    path = args.log.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Reporte en {path}", flush=True)
    with path.open("a", encoding="utf-8") as log:
        print("\n" + "=" * 90, file=log)
        print(f"BARRIDO DE PADDING | {datetime.now().astimezone().isoformat(timespec='seconds')}",
              file=log, flush=True)
        try:
            run_experiment(args, log)
        except Exception:
            print("\nBARRIDO INCOMPLETO", file=log)
            traceback.print_exc(file=log)
            raise
        print("\nBARRIDO COMPLETO", file=log)


if __name__ == "__main__":
    main()
