"""
run_on_board.py -- every measurement for the model that is on the board right now.

    python src/run_on_board.py --team 7 --port COM5

Run it once after uploading each model. It:
  1. reads INFO (which model, how big)
  2. streams your 120 held-out test windows and records the board's answers,
     once with every kernel the model can use (c; and for int8 also ansi and simd)
  3. puts the weights in flash, then SRAM, then PSRAM, and with every kernel times
     200 warm inferences and 100 cold ones (cache emptied before each)
and saves everything in artifacts/target_6/results_<model>.json by default.
Use --out-dir to keep additional model runs under a different target's artifacts.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from board_link import Board
from team_motion import GESTURES, get_window, test_list


def host_predict(model_path, windows):
    """Predict with NumPy using the exported model and the firmware's C arithmetic path."""
    with np.load(model_path, allow_pickle=False) as model:
        raw = np.asarray(windows, dtype=np.int16)
        if raw.ndim != 3 or raw.shape[1:] != (100, 6):
            raise ValueError(f"windows must have shape (N, 100, 6), got {raw.shape}")
        mu = model["mu"].astype(np.float32).reshape(1, 1, 6)
        sd = model["sd"].astype(np.float32).reshape(1, 1, 6)
        x = ((raw.astype(np.float32) - mu) / sd).reshape(len(raw), 600)

        if str(model["kind"]) == "float":
            a = x
            layer = 0
            while f"W{layer}" in model:
                w = model[f"W{layer}"].astype(np.float32)
                b = model[f"b{layer}"].astype(np.float32)
                a = a @ w.T + b
                if f"W{layer + 1}" in model:
                    a = np.maximum(a, np.float32(0))
                layer += 1
            return a.argmax(axis=1).astype(int)

        if str(model["kind"]) != "int8":
            raise ValueError(f"unsupported model kind: {model['kind']}")
        scale = np.float32(model["in_scale0"])
        a = np.clip(np.floor(x / scale + np.float32(0.5)), -127, 127).astype(np.int8)
        layer = 0
        while f"Wq{layer}" in model:
            w = model[f"Wq{layer}"].astype(np.int8)
            b = model[f"bq{layer}"].astype(np.int32)
            acc = a.astype(np.int32) @ w.astype(np.int32).T + b
            if f"Wq{layer + 1}" in model:
                next_scale = np.float32(model[f"in_scale{layer + 1}"])
                requant = np.float32(np.float32(model[f"in_scale{layer}"]) *
                                     np.float32(model[f"w_scale{layer}"]) / next_scale)
                a = np.clip(np.floor(acc.astype(np.float32) * requant + np.float32(0.5)),
                            0, 127).astype(np.int8)
            else:
                return acc.argmax(axis=1).astype(int)
            layer += 1
    raise RuntimeError("model archive contains no inference layers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", type=int, required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--warm", type=int, default=200)
    ap.add_argument("--cold", type=int, default=100)
    ap.add_argument("--out-dir", default="artifacts/target_6",
                    help="result directory relative to the repository root (default: artifacts/target_6)")
    a = ap.parse_args()

    b = Board(a.port)
    info = b.info()
    name, kernels = info["model"], info["kernels"].split(",")
    print(f"board model: {name} ({info['model_type']}, {info['weight_bits']}-bit weights), "
          f"{info['model_bytes']:,} bytes of weights and biases")
    if name == "demo":
        print("  (this is the demo model: upload one of your own before you measure)")

    tl = test_list(a.team)
    windows = [get_window(a.team, w, test=True) for w, _ in tl]
    labels = np.array([GESTURES.index(g) for _, g in tl])
    repo_root = Path(__file__).resolve().parents[1]
    archive = repo_root / "artifacts" / "models" / f"model_{name}.npz"
    host_answers = host_predict(archive, windows) if archive.is_file() else None

    res = dict(team=a.team, model=name, info=info, accuracy={}, answers={}, scores=None, bench=[], place_errors={},
               host_reference=(dict(kernel="c", accuracy=round(float((host_answers == labels).mean()), 4),
                                    answers=host_answers.tolist()) if host_answers is not None else None),
               host_parity={})
    b.cmd("PLACE flash")
    for k in kernels:
        print(b.cmd(f"KERNEL {k}"))
        preds, summary = b.stream(windows)
        ans = np.array([p["cls"] for p in preds])
        res["accuracy"][k] = round(float((ans == labels).mean()), 4)
        res["answers"][k] = ans.tolist()
        if host_answers is not None:
            res["host_parity"][k] = dict(matches=int((ans == host_answers).sum()), total=len(host_answers))
        if k == "c": res["scores"] = [[round(v, 5) for v in p["scores"]] for p in preds]
        parity = (f"; host C-reference parity {res['host_parity'][k]['matches']}/{len(host_answers)}"
                  if host_answers is not None else "")
        print(f"  kernel {k:5s}: accuracy {res['accuracy'][k]:.3f} on {len(labels)} held-out windows{parity}")
    for k in kernels[1:]:
        same = int((np.array(res["answers"][k]) == np.array(res["answers"]["c"])).sum())
        print(f"  {k} gives the same answer as c on {same}/{len(labels)} windows")

    for place in ("flash", "sram", "psram"):
        r = b.cmd(f"PLACE {place}")
        if not r.startswith("OK"):
            res["place_errors"][place] = r
            print(f"  {r}")
            continue
        for k in kernels:
            b.cmd(f"KERNEL {k}")
            for cold, n in ((0, a.warm), (1, a.cold)):
                r = b.cmd(f"BENCH n={n} cold={cold}", timeout=120)
                if not r.startswith("BENCH"):
                    print("  ", r); continue
                d = dict(kv.split("=", 1) for kv in r[6:].split())
                row = dict(place=place, kernel=k, cold=cold, avg_us=float(d["avg_us"]), min_us=int(d["min_us"]), max_us=int(d["max_us"]))
                res["bench"].append(row)
                print(f"  {place:5s} {k:5s} {'cold' if cold else 'warm'}: {row['avg_us']:9.1f} us average "
                      f"(min {row['min_us']}, max {row['max_us']})")
    b.cmd("PLACE flash"); b.cmd("KERNEL c")
    outdir = Path(a.out_dir)
    if not outdir.is_absolute():
        outdir = repo_root / outdir
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"results_{name}.json"
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(f"saved {out.relative_to(repo_root)}")


if __name__ == "__main__":
    main()
