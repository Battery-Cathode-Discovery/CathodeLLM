"""MatterSim relaxation, hull and oxidation states of the CrystaLLM-pi generated structures.

Unchanged copy of the cathode/Na pipeline (cathode_discovery/mattersim_pipeline.py): relaxation,
E_hull and novelty by mattergen-evaluate (MatterSim, MatterGen reference), so the numbers are
directly comparable with the MatterGen, Na-ion and K-Ont runs. Folders come from the environment
(set by 03_mattersim_ehull.slurm):
  GEN_DIR   folder holding <subfolder>/*.cif   (written by stage_mattersim.py)
  WORK_DIR  output folder
  CHUNK_SIZE structures per mattergen-evaluate call

python mattersim_pipeline.py prepare           flatten staged CIFs into fixed chunks (adds only new ones)
python mattersim_pipeline.py worker            relax + hull chunks with mattergen-evaluate (one per GPU)
python mattersim_pipeline.py collect           relaxed CIFs + BVS before/after relaxation -> one CSV
"""
import argparse
import csv
import json
import os
import signal
import socket
import subprocess
import zipfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from pymatgen.analysis.bond_valence import BVAnalyzer
from pymatgen.core import Structure

SCRIPT_DIR = Path(__file__).resolve().parent
GEN_DIR = Path(os.environ.get("GEN_DIR", SCRIPT_DIR.parent / "results_cathodes_stable")).resolve()
OXI_JSON = Path(os.environ.get("OXI_JSON", SCRIPT_DIR / "valid_oxi_states.json"))

WORK_DIR = Path(os.environ.get("WORK_DIR", SCRIPT_DIR / "mattersim_relax")).resolve()
CHUNK_DIR = WORK_DIR / "chunks"
METRICS_DIR = WORK_DIR / "metrics"
CLAIMS_DIR = WORK_DIR / ".claims"
RELAXED_DIR = WORK_DIR / "relaxed_cifs"
INDEX_CSV = WORK_DIR / "chunk_index.csv"
OUT_CSV = WORK_DIR / "mattersim_oxi_hull.csv"

CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", 400))
TIMEOUT_S = 120     # per-structure BVS limit


# ---------------------------------------------------------------- BVS

class _Timeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _Timeout()


def species_label(elem, oxi):
    if oxi > 0:
        return f"{elem}{oxi}+"
    if oxi < 0:
        return f"{elem}{abs(oxi)}-"
    return f"{elem}0"


def analyse(item):
    """BVS oxidation states for one structure (CIF text or Structure dict)."""
    sid, kind, payload = item
    rec = {"oxi": None, "status": "failed", "mixed": None, "formula": None, "error": None}
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(TIMEOUT_S)
    try:
        struct = Structure.from_str(payload, fmt="cif") if isinstance(payload, str) else Structure.from_dict(payload)
        rec["formula"] = struct.composition.reduced_formula
        per_elem = {}
        for site, val in zip(struct, BVAnalyzer().get_valences(struct)):
            vals = val if isinstance(val, list) else [val]
            per_elem.setdefault(site.specie.symbol, set()).update(int(v) for v in vals)
        rec["oxi"] = "-".join(sorted(species_label(el, v) for el, vs in per_elem.items() for v in vs))
        rec["mixed"] = any(len(v) > 1 for v in per_elem.values())
        rec["status"] = "ok"
    except _Timeout:
        rec["status"] = "timeout"
    except Exception as exc:
        rec["error"] = str(exc)[:150]
    finally:
        signal.alarm(0)
    return sid, kind, rec


# ---------------------------------------------------------------- prepare

def cmd_prepare():
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    assigned = {}
    if INDEX_CSV.exists():
        with INDEX_CSV.open() as f:
            assigned = {r["structure_id"]: r["chunk"] for r in csv.DictReader(f)}

    new = []
    for sub in sorted(p for p in GEN_DIR.iterdir() if p.is_dir()):
        folder, zip_path = sub.name, sub / "generated_crystals_cif.zip"
        if zip_path.exists():                       # zipped output of mattergen-generate
            with zipfile.ZipFile(zip_path) as z:
                files = [(os.path.basename(n), z.read(n)) for n in sorted(z.namelist()) if n.endswith(".cif")]
        else:                                       # or loose gen_N.cif files
            files = [(p.name, p.read_bytes()) for p in sorted(sub.glob("*.cif"))]
        for name, data in files:
            sid = f"{folder}_{name}"
            if sid not in assigned:
                new.append((sid, data))
    print(f"read {GEN_DIR}: {len(new)} new CIFs")

    # New structures always go into new chunks, so finished chunks never change
    first = len(set(assigned.values()))
    rows = []
    for k in range(0, len(new), CHUNK_SIZE):
        chunk = f"chunk_{first + k // CHUNK_SIZE:04d}"
        (CHUNK_DIR / chunk).mkdir(exist_ok=True)
        for sid, data in new[k:k + CHUNK_SIZE]:
            (CHUNK_DIR / chunk / sid).write_bytes(data)
            rows.append((sid, chunk))

    write_header = not INDEX_CSV.exists()
    with INDEX_CSV.open("a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["structure_id", "chunk"])
        w.writerows(rows)
    n_chunks = len(set(assigned.values()) | {c for _, c in rows})
    print(f"{len(assigned)} structures already chunked, {len(new)} new -> {n_chunks} chunks of up to {CHUNK_SIZE}")


# ---------------------------------------------------------------- worker

def cmd_worker():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    CLAIMS_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"[{socket.gethostname()} w{os.environ.get('WORKER_ID', '0')}]"
    done = failed = 0
    for d in sorted(p for p in CHUNK_DIR.iterdir() if p.is_dir()):
        out = METRICS_DIR / f"{d.name}.json"
        if out.exists():
            continue
        # mkdir is atomic: only one worker can claim each chunk
        try:
            (CLAIMS_DIR / d.name).mkdir()
        except FileExistsError:
            continue

        tmp = METRICS_DIR / f"tmp_{d.name}.json"
        print(f"{tag} evaluating {d.name} ({len(list(d.glob('*.cif')))} structures)", flush=True)
        result = subprocess.run(["mattergen-evaluate", str(d), "--save_detailed_as", str(tmp)])
        if result.returncode == 0 and tmp.exists():
            tmp.replace(out)
            done += 1
            print(f"{tag} finished {d.name}", flush=True)
        else:
            failed += 1
            print(f"{tag} FAILED {d.name} (exit {result.returncode})", flush=True)
    print(f"{tag} worker completed: {done} chunks done, {failed} failed", flush=True)


# ---------------------------------------------------------------- collect

def load_detailed(path):
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        keys = list(data)
        n = len(data[keys[0]])
        return [{k: data[k][i] for k in keys} for i in range(n)]
    return data


def cmd_collect(nproc):
    RELAXED_DIR.mkdir(parents=True, exist_ok=True)
    targets = [e["oxidation_states"] for e in json.loads(OXI_JSON.read_text())] if OXI_JSON.exists() else []

    records = {}
    items = []
    mismatched = 0
    for d in sorted(p for p in CHUNK_DIR.iterdir() if p.is_dir()):
        # mattergen-evaluate reads the chunk's CIFs in sorted order
        files = sorted(p.name for p in d.glob("*.cif"))
        for sid in files:
            # <folder>_gen_N.cif (MatterGen) or <system>_<id>.cif (e.g. Kont G025-...-0001.cif)
            folder = sid.rsplit("_gen_", 1)[0] if "_gen_" in sid else sid.split("_", 1)[0]
            idx = int(folder[:4]) if folder[:4].isdigit() else None
            records[sid] = {
                "structure_id": sid,
                "group": folder,
                "target_oxidation_states": targets[idx] if idx is not None and idx < len(targets) else "",
                "relaxed": False,
            }
            items.append((sid, "initial", (d / sid).read_text()))

        metrics = METRICS_DIR / f"{d.name}.json"
        if not metrics.exists():
            continue
        rows = load_detailed(metrics)
        if len(rows) != len(files):
            print(f"WARNING {d.name}: {len(rows)} metric rows for {len(files)} CIFs, using the first {min(len(rows), len(files))}")
        for sid, row in zip(files, rows):
            entry = row.get("entry")
            if isinstance(entry, str):
                entry = json.loads(entry)
            rec = records[sid]
            rec["e_above_hull_per_atom"] = row.get("energy_above_hull_per_atom")
            rec["is_novel"] = row.get("is_novel")
            rec["is_unique_in_chunk"] = row.get("is_unique")
            if not entry or "structure" not in entry:
                continue
            relaxed = Structure.from_dict(entry["structure"])
            relaxed.to(filename=str(RELAXED_DIR / sid))
            rec["relaxed"] = True
            rec["formula_relaxed"] = relaxed.composition.reduced_formula
            items.append((sid, "relaxed", relaxed.as_dict()))

    print(f"BVS on {len(items)} structures (initial + relaxed) with {nproc} processes...")
    with Pool(nproc) as pool:
        for i, (sid, kind, rec) in enumerate(pool.imap_unordered(analyse, items, chunksize=8), 1):
            r = records[sid]
            if kind == "initial":
                r["formula_initial"] = rec["formula"]
            r[f"bvs_status_{kind}"] = rec["status"]
            r[f"oxi_{kind}"] = rec["oxi"]
            r[f"mixed_valence_{kind}"] = rec["mixed"]
            r[f"target_match_{kind}"] = (rec["oxi"] == r["target_oxidation_states"]) if rec["oxi"] else False
            if i % 2000 == 0:
                print(f"  {i}/{len(items)}", flush=True)

    # Formula check confirms the metric rows line up with the CIF files
    for r in records.values():
        if r.get("relaxed") and r.get("formula_initial") and r.get("formula_relaxed") != r["formula_initial"]:
            mismatched += 1
        r["oxi_changed_on_relax"] = (r.get("oxi_initial") != r.get("oxi_relaxed")) if r.get("relaxed") else None

    cols = ["structure_id", "group", "target_oxidation_states",
            "formula_initial", "bvs_status_initial", "oxi_initial", "mixed_valence_initial", "target_match_initial",
            "relaxed", "formula_relaxed", "e_above_hull_per_atom", "is_novel", "is_unique_in_chunk",
            "bvs_status_relaxed", "oxi_relaxed", "mixed_valence_relaxed", "target_match_relaxed", "oxi_changed_on_relax"]
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for sid in sorted(records):
            w.writerow(records[sid])

    rs = list(records.values())
    relaxed = [r for r in rs if r["relaxed"]]
    c = Counter()
    for r in rs:
        c["initial_ok"] += r.get("bvs_status_initial") == "ok"
        c["initial_match"] += bool(r.get("target_match_initial"))
    for r in relaxed:
        c["relaxed_ok"] += r.get("bvs_status_relaxed") == "ok"
        c["relaxed_match"] += bool(r.get("target_match_relaxed"))
        c["changed"] += bool(r.get("oxi_changed_on_relax"))
        eh = r.get("e_above_hull_per_atom")
        c["hull_0.1"] += eh is not None and eh <= 0.1

    print(f"\nStructures: {len(rs)}   relaxed: {len(relaxed)}")
    print(f"BVS assigned   initial: {c['initial_ok']}/{len(rs)}   relaxed: {c['relaxed_ok']}/{len(relaxed)}")
    print(f"Target match   initial: {c['initial_match']}/{len(rs)}   relaxed: {c['relaxed_match']}/{len(relaxed)}")
    print(f"Oxidation states changed on relaxation: {c['changed']}/{len(relaxed)}")
    print(f"E_hull <= 0.1 eV/atom: {c['hull_0.1']}/{len(relaxed)}")
    if mismatched:
        print(f"WARNING: {mismatched} relaxed structures changed formula; check the row/file alignment")
    print(f"\nSaved {OUT_CSV}\nRelaxed CIFs in {RELAXED_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "worker", "collect"])
    parser.add_argument("--nproc", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    args = parser.parse_args()
    if args.step == "prepare":
        cmd_prepare()
    elif args.step == "worker":
        cmd_worker()
    else:
        cmd_collect(args.nproc)
