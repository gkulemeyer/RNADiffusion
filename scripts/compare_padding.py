"""Prueba pareada de padding para RNADiffusion (perf/diffusion).

Desde la raíz del repo: python scripts/compare_padding.py
"""
import argparse
import hashlib
import sys
import tempfile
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
from src.ensemble import SequenceEnsemble, _pack_map, process_sample
from src.io import load_model_checkpoint
from src.run_io import RunIO


RUN = ROOT / "logs/ArchiveII_simfold_weighted_unet_k5_2bot_v3/sim60/2/t10"
K_VALUES = (1, 7, 16)
FIXED_LENGTH = 512
CASES = {
    "A": "BS=1, padding dinámico del loader",
    "B": "BS=1, padding fijo a 512",
    "C": "BS=1, padding del batch original de 16",
    "D": "BS=16, padding dinámico del loader",
}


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
def generate(model, loader, case, widths, seeds, threshold, folder, amp):
    device = next(model.parameters()).device
    folder.mkdir()
    if device.type == "cuda":
        tr.cuda.synchronize()
        tr.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    for batch in tqdm(loader, desc=case, leave=False):
        ids = batch["id"]
        lengths = batch["length"]
        embedding = batch["embedding"].to(device)
        width = embedding.size(-1)
        if case == "B":
            width = FIXED_LENGTH
        elif case == "C":
            width = widths[ids[0]]
        elif case == "D" and any(widths[key] != width for key in ids):
            raise ValueError("El orden o el padding del loader de BS=16 cambió.")
        if width < embedding.size(-1):
            raise ValueError(f"El ancho {width} truncaría una secuencia.")
        if width > embedding.size(-1):
            embedding = F.pad(embedding, (0, width - embedding.size(-1)))

        condition = OneHotEmbedding.outer_emb(embedding)
        raw = [tr.empty((len(seeds), n, n), dtype=tr.int8) for n in lengths]
        processed = [tr.empty_like(x) for x in raw]
        for j, seed in enumerate(seeds):
            xt, logits = sample(model, condition, ids, lengths, seed, amp)
            for i, n in enumerate(lengths):
                matrix = xt[i, :n, :n]
                pairs = process_sample(matrix, logits[i, :, :n, :n], threshold)
                raw[i][j].copy_(matrix)
                processed[i][j].copy_(pairs)

        for i, (key, n) in enumerate(zip(ids, lengths)):
            target = batch["contact_oh"][i, :, :n, :n].argmax(dim=0).to(tr.int8)
            tr.save({
                "id": key, "length": n, "padded_length": width,
                "sample_seeds": seeds, "encoding": "packbits",
                "raw_samples": _pack_map(raw[i]),
                "processed_samples": _pack_map(processed[i]),
                "target": _pack_map(target),
            }, folder / f"{key}.pt")

    if device.type == "cuda":
        tr.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = "N/D"
    if device.type == "cuda":
        peak = f"{tr.cuda.max_memory_allocated() / 2**30:.3f} GiB"
    return f"{case}    {seconds:8.2f} s    VRAM pico {peak}"


def compare(output, ids, seeds, log):
    rows = []
    for key in ids:
        samples = {case: SequenceEnsemble(output / case / f"{key}.pt") for case in CASES}
        ref = samples["D"]
        for case, member in samples.items():
            if (member.sample_seeds != seeds or member.num_samples != len(seeds)
                    or not tr.equal(member.target, ref.target)):
                raise ValueError(f"Datos inconsistentes para {key} en {case}.")
        widths = {case: member.data["padded_length"] for case, member in samples.items()}
        if widths["C"] != widths["D"]:
            raise ValueError(f"Padding distinto en C y D para {key}.")

        for kind in ("processed", "raw"):
            c = samples["C"].get_samples(kind)
            d = samples["D"].get_samples(kind)
            # Diferencias exactas de mapas completos en los 16 miembros emparejados.
            changed = int((c != d).flatten(1).any(dim=1).sum())
            for k in K_VALUES:
                row = dict(id=key, length=ref.length, pad_A=widths["A"], pad_CD=widths["D"],
                           tipo=kind, K=k, mapas_CD_distintos=changed)
                for case, member in samples.items():
                    row[case] = member.consensus_f1(slice(0, k), sample_type=kind)
                for first, second in (("C", "A"), ("B", "A"), ("D", "C")):
                    row[f"{first}-{second}"] = row[first] - row[second]
                rows.append(row)

    scores = pd.DataFrame(rows)
    columns = ["A", "B", "C", "D", "C-A", "B-A", "D-C"]
    print("\nF1 MEDIO POR RNA | mayoría estricta de las primeras K muestras", file=log)
    print("C-A y B-A cambian el padding a BS=1. D-C cambia el batch a igual padding.", file=log)
    print("K=1 usa la primera muestra. Las diferencias son absolutas en escala 0 a 1.", file=log)
    changed_pad = scores.pad_A != scores.pad_CD
    for label, frame in [("Todos", scores), ("Solo RNA con distinto padding A/C", scores[changed_pad])]:
        print(f"\n{label} | n={frame.id.nunique()}", file=log)
        if not frame.empty:
            means = frame.groupby(["tipo", "K"])[columns].mean()
            print(means.to_string(float_format="{:.6f}".format), file=log)

    print("\nCONTROL C/D | mapas distintos entre pares con igual RNA y semilla", file=log)
    for kind, group in scores[scores.K == K_VALUES[0]].groupby("tipo"):
        count = group.mapas_CD_distintos.sum()
        print(f"{kind}    {count}/{len(group) * len(seeds)} mapas", file=log)
    print("\nDETALLE POR RNA | pad_A y pad_CD son anchos totales en nt. B usa 512.", file=log)
    print("mapas_CD_distintos cuenta los 16 miembros, independientemente de K.", file=log)
    print(scores.to_string(index=False, float_format="{:.6f}".format), file=log)


def run_experiment(args, output, log):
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
    amp = args.amp and device.type == "cuda"
    if args.amp and not amp:
        raise RuntimeError("--amp requiere CUDA.")
    loaders = {bs: build_dataloader(config, "test", batch_size=bs, shuffle=False)
               for bs in (1, 16)}
    # El propio collate del repo determina la longitud de referencia, incluido el último batch.
    widths = {}
    for batch in loaders[16]:
        for key in batch["id"]:
            if key in widths:
                raise ValueError(f"ID de test repetido: {key}")
            widths[key] = batch["embedding"].size(-1)
    if not widths or max(widths.values()) > FIXED_LENGTH:
        raise ValueError("Revisá que test tenga secuencias de hasta 512 nt.")
    if list(widths) != list(loaders[1].dataset.ids):
        raise ValueError("Los loaders no tienen los mismos IDs en el mismo orden.")

    seed = int(config["ensemble"]["base_seed"])
    seeds = list(range(seed, seed + max(K_VALUES)))
    threshold = float(config["ensemble"]["threshold"])
    hardware = tr.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"ArchiveII | sim60 | fold 2 | T=10 | test | {len(widths)} RNA", file=log)
    print(f"Checkpoint  {run.best_ckpt_path}\nPartición  {data['partition_path']}", file=log)
    print(f"{hardware} | PyTorch {tr.__version__} | AMP FP16={amp}", file=log)
    print(f"Semillas base {seed} a {seeds[-1]} | umbral {threshold}", file=log)
    print("Ruido por ID y semilla, compartido en x_T y todos los pasos de A a D.", file=log)
    for case, label in CASES.items():
        print(f"{case}    {label}", file=log)
    print("\nGENERACIÓN | incluye guardado y postprocesamiento, modelo ya cargado", file=log, flush=True)
    for case in CASES:
        loader = loaders[16] if case == "D" else loaders[1]
        line = generate(model, loader, case, widths, seeds, threshold, output / case, amp)
        print(line, flush=True)
        print(line, file=log, flush=True)
    compare(output, widths, seeds, log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN, help="Carpeta que contiene train/")
    parser.add_argument("--log", type=Path, default=ROOT / "compare_padding.log")
    parser.add_argument("--amp", action="store_true", help="Activar AMP FP16 en CUDA")
    parser.add_argument("--keep-ensembles", action="store_true", help="Guardar los .pt de A a D")
    args = parser.parse_args()
    path = args.log.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Reporte en {path}", flush=True)
    with path.open("a", encoding="utf-8") as log:
        print("\n" + "=" * 78, file=log)
        print(f"Inicio  {datetime.now().astimezone().isoformat(timespec='seconds')}", file=log, flush=True)
        try:
            if args.keep_ensembles:
                output = Path(tempfile.mkdtemp(prefix="padding_", dir=path.parent))
                print(f"Ensembles  {output}", file=log)
                run_experiment(args, output, log)
            else:
                with tempfile.TemporaryDirectory(dir=path.parent) as temp:
                    run_experiment(args, Path(temp), log)
        except Exception:
            print("\nCOMPARACIÓN INCOMPLETA", file=log)
            traceback.print_exc(file=log)
            raise
        print("\nCOMPARACIÓN COMPLETA", file=log)


if __name__ == "__main__":
    main()
