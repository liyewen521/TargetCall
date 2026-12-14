"""Check each seed with the packed TargetCall reference and a fresh, isolated ACSim process."""

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch

root = Path(__file__).resolve().parent
train = root.parent.parent
sys.path.insert(0, str(train))
from make_mixer_vectors import instruction_fields, mixer_output, trace_matrix

source = Path(sys.argv[1]).resolve()
demo = Path(sys.argv[2]).resolve()
workers = int(sys.argv[3])
model_path = source / "model.onnx"
fields = instruction_fields(next(source.glob("*_sm_0.inst")))
torch.set_num_threads(1)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_input(seed):
    # Same 3996-sample seed convention and 3-frame context as the validated seed 0.
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((1, 1, 1, 3996), generator=g)
    quant = torch.quantize_per_tensor(x, 1.0 / 32.0, 128, torch.quint8)
    frames = (quant.int_repr().numpy().astype(np.int16) - 128).astype(np.int8).reshape(1332, 3)
    padded = np.pad(frames, ((1, 1), (0, 0)))
    return np.concatenate([padded[:-2], padded[1:-1], padded[2:]], axis=1)


def atomic_save(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        np.save(tmp, np.ascontiguousarray(value), allow_pickle=False)
    os.replace(tmp.name, path)


def one(seed):
    tag = f"{seed:03}"
    job = root / tag
    job.mkdir(exist_ok=True)
    summary = job / "result.json"
    if summary.is_file():
        return json.loads(summary.read_text())
    inputs = make_input(seed)
    if seed == 0:
        np.testing.assert_array_equal(inputs, np.load(source / "vectors/input_000.npy"))
    expected = mixer_output(model_path, inputs, fields)
    if expected.shape != (1332, 5) or expected.dtype != np.int8:
        raise ValueError("unexpected software output shape or type")
    if seed == 0:
        np.testing.assert_array_equal(expected, np.load(train / "runs/mixer_context12_int8/output_000.npy"))
    in_path = job / f"input_{tag}.npy"
    reference = job / f"output_{tag}.npy"
    simulated = job / f"cmodel_{tag}.npy"
    atomic_save(in_path, inputs)
    atomic_save(reference, expected)
    print("START", seed, flush=True)
    # ACSim writes input/output copies next to the case. Each process needs its own copy.
    with tempfile.TemporaryDirectory(dir=job, prefix="sim_") as temp:
        work = Path(temp)
        for name in ("arch_16.yaml", "arch_256.yaml"):
            shutil.copyfile(demo / name, work / name)
        shutil.copytree(source / "case", work / "case")
        for path in [*source.glob("case*.bin"), source / "case_cfg.txt"]:
            shutil.copyfile(path, work / path.name)
        cmd = [sys.executable, "-Bu", str(demo / "acsim/acsim.py"), "--case_path", str(work / "case"),
               "--seed", str(seed), "--npy_folder", str(job)]
        with (job / "cmodel.log").open("w") as log:
            subprocess.run(cmd, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=3600)
        log_text = (job / "cmodel.log").read_text()
        if "completed the simulation" not in log_text:
            raise ValueError("missing simulation completion")
        trace = work / f"case_{seed}"
        dumps = list(trace.glob("*_csim_out.npz"))
        if len(dumps) != 100:
            raise ValueError(f"expected 100 operator dumps, got {len(dumps)}")
        for name in ("net_csim_input.npz", "net_csim_output.npz"):
            shutil.copyfile(trace / name, job / name)
        actual_input = trace_matrix(job / "net_csim_input.npz", inputs.shape)
        np.testing.assert_array_equal(inputs, actual_input)
        actual = trace_matrix(job / "net_csim_output.npz", expected.shape)
        diff = np.abs(actual.astype(np.int64) - expected.astype(np.int64))
        atomic_save(simulated, actual.astype(np.int8))
        if diff.any():
            for name in ("98_csim_out.npz", "99_csim_out.npz"):
                shutil.copyfile(trace / name, job / name)
        row = {"seed":seed, "input_match":True, "ops":len(dumps), "elements":int(diff.size),
               "mismatches":int(np.count_nonzero(diff)), "max_abs":int(diff.max()), "mae":float(diff.mean()),
               "byte_equal":reference.read_bytes() == simulated.read_bytes(),
               "input_sha256":digest(in_path), "targetcall_sha256":digest(reference),
               "cmodel_sha256":digest(simulated)}
    tmp = job / "result.tmp"
    tmp.write_text(json.dumps(row, indent=2))
    tmp.replace(summary)
    print("FINISH", seed, row["mismatches"], row["byte_equal"],flush=True)
    return row


def main():
    seeds = list(map(int,sys.argv[4:])) or list(range(50))
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(one, seed):seed for seed in seeds}
        for task in as_completed(pending):
            seed = pending[task]
            try:
                task.result()
            except Exception:
                traceback.print_exc()
                failures.append(seed)
                print("FAIL",seed,flush=True)
    results = [json.loads(p.read_text()) for p in sorted(root.glob("???/result.json"))]
    if results:
        with (root / "results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    print("DONE",len(results),"failed",failures,flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())

