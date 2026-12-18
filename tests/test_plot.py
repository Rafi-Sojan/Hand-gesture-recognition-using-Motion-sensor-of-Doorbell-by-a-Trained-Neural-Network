"""Generate the project-wide target plots and validate Target 3/4 evidence.

Run from the repository root with:
    python tests/test_plot.py

The script regenerates plots for Targets 1–9 from saved Team 24 synthetic data,
model archives, and board results. Its Target 3/4 evidence helpers recompute
predictions and check them against the saved confusion matrices and results.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from team_motion import GESTURES, get_window, test_list, train_list  # noqa: E402


TEAM = 24
BITS = (8, 6, 4, 3, 2)
COLORS = {8: "#2369a8", 6: "#259c72", 4: "#e59b22", 3: "#d65b4a", 2: "#8056a5"}
MODEL_NAMES = ("float", "ptq8", "ptq2", "qat2")
PLACEMENTS = ("flash", "sram", "psram")
KERNELS = ("c", "ansi", "simd")
CLASS_COLORS = {
    "idle": "#4c78a8", "wave": "#f58518", "circle": "#54a24b",
    "shake": "#e45756", "knock": "#72b7b2", "tilt": "#b279a2",
}
MODEL_COLORS = {"float": "#4c78a8", "ptq8": "#f58518", "ptq2": "#e45756", "qat2": "#54a24b"}


def _float_forward(params, values):
    a = np.asarray(values, dtype=np.float32)
    for i, (weight, bias) in enumerate(params):
        a = a @ weight.T + bias
        if i < len(params) - 1:
            a = np.maximum(a, np.float32(0.0))
    return a


def _float_layer_inputs(params, values):
    a = np.asarray(values, dtype=np.float32)
    inputs = []
    for i, (weight, bias) in enumerate(params):
        inputs.append(a)
        a = a @ weight.T + bias
        if i < len(params) - 1:
            a = np.maximum(a, np.float32(0.0))
    return inputs


def _quantise_input(values, scale):
    return np.clip(np.floor(values / scale + np.float32(0.5)), -127, 127).astype(np.int8)


def _load_int_layers(archive):
    layers = []
    for i in range(3):
        layers.append(
            {
                "Wq": archive[f"Wq{i}"].astype(np.int8),
                "bq": archive[f"bq{i}"].astype(np.int32),
                "w_scale": np.float32(archive[f"w_scale{i}"]),
                "in_scale": np.float32(archive[f"in_scale{i}"]),
            }
        )
    return layers


def _int_forward(layers, inputs):
    """Mirror notebook int_forward and the firmware plain C arithmetic."""
    a = np.asarray(inputs)
    if a.ndim != 2 or not np.issubdtype(a.dtype, np.integer):
        raise ValueError("quantised inputs must be a 2-D integer array")
    a = a.astype(np.int8, copy=False)
    for i, layer in enumerate(layers):
        acc = a.astype(np.int32) @ layer["Wq"].astype(np.int32).T + layer["bq"]
        if i < len(layers) - 1:
            next_scale = np.float32(layers[i + 1]["in_scale"])
            multiplier = np.float32(
                float(layer["in_scale"]) * float(layer["w_scale"]) / float(next_scale)
            )
            a = np.clip(
                np.floor(acc.astype(np.float32) * multiplier + np.float32(0.5)), 0, 127
            ).astype(np.int8)
        else:
            output_scale = np.float32(float(layer["in_scale"]) * float(layer["w_scale"]))
            return acc.astype(np.float32) * output_scale
    raise RuntimeError("inference did not reach an output layer")


def _confusion(labels, predictions):
    matrix = np.zeros((len(GESTURES), len(GESTURES)), dtype=np.int32)
    np.add.at(matrix, (labels, predictions), 1)
    return matrix


def _read_confusion(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if rows[0][1:] != GESTURES:
        raise ValueError(f"unexpected class order in {path}")
    return np.asarray([[int(value) for value in row[1:]] for row in rows[1:]], dtype=np.int32)


def _accuracy(predictions, labels):
    return float(np.mean(predictions == labels))


def _wilson(correct, total, z=1.96):
    p = correct / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return float(center - half), float(center + half)


def _save(fig, folder, filename):
    path = folder / filename
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path.relative_to(ROOT).as_posix()


def _write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _plot_confusion(ax, matrix, title, vmax=20):
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
    ax.set_title(title)
    ax.set_xticks(range(len(GESTURES)), GESTURES, rotation=45, ha="right")
    ax.set_yticks(range(len(GESTURES)), GESTURES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for y in range(len(GESTURES)):
        for x in range(len(GESTURES)):
            color = "white" if matrix[y, x] > vmax * 0.55 else "#202020"
            ax.text(x, y, str(matrix[y, x]), ha="center", va="center", color=color, fontsize=8)
    return image


def load_evidence():
    float_path = ROOT / "artifacts/models/model_float.npz"
    float_archive = np.load(float_path, allow_pickle=False)
    mu, sd = float_archive["mu"].astype(np.float32), float_archive["sd"].astype(np.float32)
    params = [(float_archive[f"W{i}"].astype(np.float32), float_archive[f"b{i}"].astype(np.float32)) for i in range(3)]

    train_items, heldout_items = train_list(TEAM), test_list(TEAM)
    xraw = np.asarray([get_window(TEAM, wid) for wid, _ in train_items])
    ytrain = np.asarray([GESTURES.index(label) for _, label in train_items], dtype=np.int32)
    xtest_raw = np.asarray([get_window(TEAM, wid, test=True) for wid, _ in heldout_items])
    ytest = np.asarray([GESTURES.index(label) for _, label in heldout_items], dtype=np.int32)
    window_ids = np.asarray([wid for wid, _ in heldout_items], dtype=np.int32)
    xtrain = ((xraw - mu) / sd).reshape(len(xraw), -1).astype(np.float32)
    xtest = ((xtest_raw - mu) / sd).reshape(len(xtest_raw), -1).astype(np.float32)

    saved_mean = xraw.mean(axis=(0, 1)).astype(np.float32)
    saved_sd = xraw.std(axis=(0, 1)).astype(np.float32)
    if not np.array_equal(saved_mean, mu) or not np.array_equal(saved_sd, sd):
        raise ValueError("regenerated Team 24 normalization differs from the saved model")

    float_scores = _float_forward(params, xtest)
    float_predictions = float_scores.argmax(axis=1)
    float_matrix = _confusion(ytest, float_predictions)
    if not np.array_equal(float_matrix, _read_confusion(ROOT / "artifacts/target_2/confusion_matrix.csv")):
        raise ValueError("regenerated float confusion matrix differs from Target 2 evidence")

    calibration = xtrain[np.random.default_rng(0).choice(len(xtrain), 300, replace=False)]
    calibration_inputs = _float_layer_inputs(params, calibration)
    heldout_inputs = _float_layer_inputs(params, xtest)
    calibration_max = np.asarray([np.max(np.abs(a)) for a in calibration_inputs], dtype=np.float32)
    heldout_max = np.asarray([np.max(np.abs(a)) for a in heldout_inputs], dtype=np.float32)
    calibration_summary = json.loads((ROOT / "artifacts/target_3/quantization_summary.json").read_text(encoding="utf-8"))
    if not np.allclose(calibration_max, calibration_summary["activation_max"], rtol=0, atol=1e-6):
        raise ValueError("recomputed calibration ranges differ from Target 3 evidence")

    results = json.loads((ROOT / "artifacts/target_4/ptq_results.json").read_text(encoding="utf-8"))
    expected = {row["bits"]: row for row in results["results"]}
    outputs = {}
    archives = {}
    for bits in BITS:
        archive_path = ROOT / f"artifacts/models/model_ptq{bits}.npz"
        archive = np.load(archive_path, allow_pickle=False)
        layers = _load_int_layers(archive)
        scores = _int_forward(layers, _quantise_input(xtest, layers[0]["in_scale"]))
        predictions = scores.argmax(axis=1)
        matrix = _confusion(ytest, predictions)
        recorded_matrix = _read_confusion(ROOT / f"artifacts/target_4/confusion_matrix_ptq{bits}.csv")
        if not np.array_equal(matrix, recorded_matrix):
            raise ValueError(f"{bits}-bit predictions do not reproduce the recorded confusion matrix")
        row = expected[bits]
        if int(np.sum(predictions == ytest)) != row["correct"]:
            raise ValueError(f"{bits}-bit accuracy does not match the recorded PTQ results")
        if int(np.sum(predictions == float_predictions)) != row["float_agreement"]:
            raise ValueError(f"{bits}-bit float agreement does not match the recorded PTQ results")
        outputs[bits] = {
            "scores": scores,
            "predictions": predictions,
            "matrix": matrix,
            "layers": layers,
            "accuracy": _accuracy(predictions, ytest),
            "agreement": float(np.mean(predictions == float_predictions)),
        }
        archives[bits] = archive

    return {
        "params": params,
        "float_archive": float_archive,
        "mu": mu,
        "sd": sd,
        "xtrain": xtrain,
        "ytrain": ytrain,
        "xtest": xtest,
        "ytest": ytest,
        "window_ids": window_ids,
        "float_scores": float_scores,
        "float_predictions": float_predictions,
        "float_matrix": float_matrix,
        "float_accuracy": _accuracy(float_predictions, ytest),
        "calibration_inputs": calibration_inputs,
        "heldout_inputs": heldout_inputs,
        "calibration_max": calibration_max,
        "heldout_max": heldout_max,
        "outputs": outputs,
        "archives": archives,
        "results": results,
    }


def save_plot_data(data):
    t3 = ROOT / "artifacts/target_3"
    t4 = ROOT / "artifacts/target_4"
    rows = []
    for i, (wid, truth) in enumerate(zip(data["window_ids"], data["ytest"])):
        row = {
            "heldout_position": i,
            "window_id": int(wid),
            "true_class": GESTURES[int(truth)],
            "float_prediction": GESTURES[int(data["float_predictions"][i])],
        }
        for bits in BITS:
            row[f"ptq{bits}_prediction"] = GESTURES[int(data["outputs"][bits]["predictions"][i])]
        rows.append(row)
    fields = list(rows[0])
    _write_csv(t3 / "per_window_predictions.csv", rows, fields)

    activation_rows = []
    summary = json.loads((t3 / "quantization_summary.json").read_text(encoding="utf-8"))
    for i, label in enumerate(("input", "hidden 1 output", "hidden 2 output")):
        heldout = data["heldout_inputs"][i]
        maximum = float(data["calibration_max"][i])
        outside = int(np.count_nonzero(np.abs(heldout) > maximum))
        activation_rows.append(
            {
                "layer": i,
                "activation": label,
                "calibration_max_abs": maximum,
                "heldout_max_abs": float(data["heldout_max"][i]),
                "heldout_elements": int(heldout.size),
                "heldout_above_calibration_range": outside,
                "heldout_above_range_percent": 100 * outside / heldout.size,
                "input_scale": float(summary["layer_metrics"][i]["input_scale"]),
            }
        )
    _write_csv(t3 / "activation_calibration_coverage.csv", activation_rows, list(activation_rows[0]))

    weight_rows = []
    class_rows = []
    storage_rows = []
    for bits in BITS:
        out = data["outputs"][bits]
        total = len(data["ytest"])
        storage = next(row for row in data["results"]["results"] if row["bits"] == bits)
        storage_rows.append(
            {
                "weight_bits": bits,
                "npz_archive_bytes": storage["archive_bytes"],
                "int8_weight_bytes": storage["int8_weight_bytes"],
                "int32_bias_bytes": storage["int8_weights_plus_int32_bias_bytes"] - storage["int8_weight_bytes"],
                "theoretical_packed_weight_bytes": storage["theoretical_packed_weight_bytes"],
            }
        )
        for class_i, label in enumerate(GESTURES):
            n = int(np.count_nonzero(data["ytest"] == class_i))
            correct = int(np.count_nonzero((data["ytest"] == class_i) & (out["predictions"] == class_i)))
            class_rows.append({"weight_bits": bits, "class": label, "correct": correct, "total": n, "accuracy": correct / n})
        for i, ((weight, _), layer) in enumerate(zip(data["params"], out["layers"])):
            dequant = layer["Wq"].astype(np.float32) * layer["w_scale"]
            error = np.abs(weight - dequant)
            weight_rows.append(
                {
                    "weight_bits": bits,
                    "layer": i,
                    "qmax": 2 ** (bits - 1) - 1,
                    "weight_scale": float(layer["w_scale"]),
                    "half_step": float(layer["w_scale"] / 2),
                    "mean_abs_error": float(error.mean()),
                    "max_abs_error": float(error.max()),
                    "zero_weight_percent": 100 * float(np.mean(layer["Wq"] == 0)),
                    "unique_quantized_values": int(np.unique(layer["Wq"]).size),
                    "weight_count": int(weight.size),
                }
            )
    _write_csv(t4 / "weight_error_by_bits.csv", weight_rows, list(weight_rows[0]))
    _write_csv(t4 / "per_class_accuracy.csv", class_rows, list(class_rows[0]))
    _write_csv(t4 / "storage_comparison.csv", storage_rows, list(storage_rows[0]))

    return activation_rows, weight_rows, class_rows, storage_rows


def plot_target_3(data, activation_rows, weight_rows):
    folder = ROOT / "artifacts/target_3/plots"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    rng = np.random.default_rng(3401)
    for i, ax in enumerate(axes):
        weight = data["params"][i][0].ravel()
        layer = data["outputs"][8]["layers"][i]
        dequant = layer["Wq"].astype(np.float32).ravel() * layer["w_scale"]
        take = np.linspace(0, len(weight) - 1, min(3000, len(weight)), dtype=np.int64)
        if len(take) > 1200:
            take = np.sort(rng.choice(take, 1200, replace=False))
        lim = float(max(np.max(np.abs(weight)), np.max(np.abs(dequant))))
        ax.scatter(weight[take], dequant[take], s=5, alpha=0.35, color="#2369a8", rasterized=True)
        ax.plot([-lim, lim], [-lim, lim], "--", color="#d65b4a", linewidth=1)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="float weight", ylabel="dequantized int8 weight", title=f"Layer {i}: scale {layer['w_scale']:.4g}")
        ax.grid(alpha=0.2)
    fig.suptitle("Target 3 — float weights and dequantized PTQ8 weights (deterministic samples)")
    paths.append(_save(fig, folder, "weights_float_vs_ptq8.png"))

    rows8 = [row for row in weight_rows if row["weight_bits"] == 8]
    x = np.arange(3)
    half = np.asarray([row["half_step"] for row in rows8])
    means = np.asarray([row["mean_abs_error"] for row in rows8]) / half
    maxima = np.asarray([row["max_abs_error"] for row in rows8]) / half
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(x - 0.18, means, width=0.36, label="mean absolute error / half-step", color="#76a9d4")
    ax.bar(x + 0.18, maxima, width=0.36, label="maximum absolute error / half-step", color="#2369a8")
    ax.axhline(1, color="#d65b4a", linestyle="--", label="rounding bound")
    ax.set_xticks(x, ["Layer 0", "Layer 1", "Layer 2"])
    ax.set_ylabel("error divided by half a quantization step")
    ax.set_title("Target 3 — PTQ8 weight error versus the rounding bound")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=8)
    paths.append(_save(fig, folder, "weight_error_vs_half_step.png"))

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for i, ax in enumerate(axes):
        weight = data["params"][i][0].ravel()
        layer = data["outputs"][8]["layers"][i]
        error_in_steps = (layer["Wq"].astype(np.float32).ravel() * layer["w_scale"] - weight) / layer["w_scale"]
        ax.hist(error_in_steps, bins=31, range=(-0.5, 0.5), color="#2369a8", alpha=0.82)
        ax.axvline(-0.5, color="#d65b4a", linestyle="--", linewidth=1)
        ax.axvline(0.5, color="#d65b4a", linestyle="--", linewidth=1)
        ax.set_title(f"Layer {i}")
        ax.set_xlabel("dequantization error / weight step")
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("weight count")
    fig.suptitle("Target 3 — PTQ8 reconstruction error distribution")
    paths.append(_save(fig, folder, "weight_error_distribution.png"))

    labels = ["Input", "Hidden 1", "Hidden 2"]
    positions = np.arange(3)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.34
    cal_max = [row["calibration_max_abs"] for row in activation_rows]
    test_max = [row["heldout_max_abs"] for row in activation_rows]
    ax.bar(positions - width / 2, cal_max, width, label="300-window calibration max", color="#259c72")
    ax.bar(positions + width / 2, test_max, width, label="held-out float max", color="#e59b22")
    ax.set_xticks(positions, labels)
    ax.set_ylabel("maximum absolute activation (normalized units)")
    ax.set_title("Target 3 — calibration range coverage on held-out inputs")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    for i, row in enumerate(activation_rows):
        ax.text(positions[i] + width / 2, test_max[i], f"above range: {row['heldout_above_calibration_range']}\n({row['heldout_above_range_percent']:.3f}%)", ha="center", va="bottom", fontsize=8)
    paths.append(_save(fig, folder, "activation_calibration_coverage.png"))

    float_acc = data["float_accuracy"] * 100
    ptq8 = data["outputs"][8]
    scores = [float_acc, ptq8["accuracy"] * 100]
    agreement = [100.0, ptq8["agreement"] * 100]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].bar(["Float", "PTQ8"], scores, color=["#777777", COLORS[8]])
    axes[0].set_ylim(0, 100); axes[0].set_ylabel("held-out accuracy (%)"); axes[0].set_title("Correct labels")
    for i, v in enumerate(scores): axes[0].text(i, v + 1, f"{v:.1f}%", ha="center")
    axes[1].bar(["Float", "PTQ8"], agreement, color=["#777777", COLORS[8]])
    axes[1].set_ylim(90, 101); axes[1].set_ylabel("matching float top-1 prediction (%)"); axes[1].set_title("Prediction agreement")
    for i, v in enumerate(agreement): axes[1].text(i, v + 0.3, f"{v:.1f}%", ha="center")
    fig.suptitle("Target 3 — float baseline and PTQ8 comparison (120 held-out windows)")
    paths.append(_save(fig, folder, "accuracy_and_agreement.png"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    im = _plot_confusion(axes[0], data["float_matrix"], "Float", vmax=20)
    _plot_confusion(axes[1], ptq8["matrix"], "PTQ8", vmax=20)
    fig.colorbar(im, ax=axes, shrink=0.8, label="held-out windows")
    fig.suptitle("Target 3 — true versus predicted gesture counts")
    paths.append(_save(fig, folder, "confusion_float_vs_ptq8.png"))
    return paths


def plot_target_4(data, activation_rows, weight_rows, class_rows, storage_rows):
    folder = ROOT / "artifacts/target_4/plots"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    results = {row["bits"]: row for row in data["results"]["results"]}
    x = np.asarray(BITS)
    accuracy = np.asarray([data["outputs"][b]["accuracy"] * 100 for b in BITS])
    agreement = np.asarray([data["outputs"][b]["agreement"] * 100 for b in BITS])
    bounds = np.asarray([_wilson(results[b]["correct"], 120) for b in BITS]) * 100
    errors = np.vstack([accuracy - bounds[:, 0], bounds[:, 1] - accuracy])
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.errorbar(x, accuracy, yerr=errors, marker="o", linewidth=2, capsize=4, label="PTQ accuracy (pooled Wilson 95% interval)", color="#2369a8")
    ax.plot(x, agreement, marker="s", linewidth=1.8, label="top-1 agreement with float", color="#259c72")
    ax.axhline(data["float_accuracy"] * 100, linestyle="--", color="#777777", label="float held-out accuracy")
    ax.set_xticks(BITS)
    ax.set_ylim(0, 105)
    ax.set_xlabel("nominal weight precision (bits)")
    ax.set_ylabel("percent of 120 held-out windows")
    ax.set_title("Target 4 — accuracy and float-prediction agreement")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    paths.append(_save(fig, folder, "accuracy_and_float_agreement.png"))

    matrix = np.asarray([[next(r["accuracy"] for r in class_rows if r["weight_bits"] == b and r["class"] == g) * 100 for g in GESTURES] for b in BITS])
    x0 = np.arange(len(GESTURES))
    width = 0.15
    fig, ax = plt.subplots(figsize=(11, 5))
    for j, bits in enumerate(BITS):
        offset = (j - (len(BITS) - 1) / 2) * width
        ax.bar(x0 + offset, matrix[j], width, label=f"{bits}-bit", color=COLORS[bits])
    ax.set_xticks(x0, GESTURES)
    ax.set_ylim(0, 105)
    ax.set_ylabel("class accuracy (%) — 20 windows per class")
    ax.set_title("Target 4 — per-gesture accuracy by weight width")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncol=5, fontsize=8)
    paths.append(_save(fig, folder, "per_class_accuracy.png"))

    fig, axes = plt.subplots(1, len(BITS), figsize=(18, 4.4))
    image = None
    for ax, bits in zip(axes, BITS):
        image = _plot_confusion(ax, data["outputs"][bits]["matrix"], f"{bits}-bit", vmax=20)
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
    fig.colorbar(image, ax=axes, shrink=0.76, label="held-out windows")
    fig.suptitle("Target 4 — confusion matrices (rows=true, columns=predicted)")
    paths.append(_save(fig, folder, "confusion_matrices_by_bits.png"))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    ascending = sorted(BITS)
    for layer_i, ax in enumerate(axes[:2]):
        mean_error = [next(r["mean_abs_error"] for r in weight_rows if r["weight_bits"] == b and r["layer"] == layer_i) for b in ascending]
        max_error = [next(r["max_abs_error"] for r in weight_rows if r["weight_bits"] == b and r["layer"] == layer_i) for b in ascending]
        ax.plot(ascending, mean_error, marker="o", color="#259c72", label="mean absolute error")
        ax.plot(ascending, max_error, marker="s", color="#d65b4a", label="maximum absolute error")
        ax.set_yscale("log")
        ax.set_xticks(ascending)
        ax.set_xlabel("weight bits")
        ax.set_ylabel("absolute dequantization error")
        ax.set_title(f"Layer {layer_i}")
        ax.grid(alpha=0.2, which="both")
        ax.legend(fontsize=7)
    zero_pct = np.asarray([[next(r["zero_weight_percent"] for r in weight_rows if r["weight_bits"] == b and r["layer"] == l) for b in ascending] for l in range(3)])
    for layer_i in range(3): axes[2].plot(ascending, zero_pct[layer_i], marker="o", label=f"Layer {layer_i}")
    axes[2].set_xticks(ascending); axes[2].set_xlabel("weight bits"); axes[2].set_ylabel("weights quantized to zero (%)")
    axes[2].set_title("Zero-valued weights")
    axes[2].grid(alpha=0.2); axes[2].legend(fontsize=7)
    fig.suptitle("Target 4 — weight reconstruction error and sparsity")
    paths.append(_save(fig, folder, "weight_error_and_sparsity.png"))

    fig, ax = plt.subplots(figsize=(8.5, 4.7))
    archive_bytes = [row["npz_archive_bytes"] for row in storage_rows]
    int8_weight_bytes = [row["int8_weight_bytes"] for row in storage_rows]
    theoretical = [row["theoretical_packed_weight_bytes"] for row in storage_rows]
    ax.plot(BITS, archive_bytes, marker="o", linewidth=2, label="measured NPZ archive", color="#2369a8")
    ax.plot(BITS, int8_weight_bytes, marker="s", label="measured int8 weight arrays", color="#259c72")
    ax.plot(BITS, theoretical, marker="^", linestyle="--", label="theoretical packed weights only", color="#e59b22")
    ax.axhline(data["float_archive_bytes"], linestyle=":", color="#777777", label="float NPZ archive")
    ax.set_xticks(BITS); ax.set_xlabel("nominal weight bits"); ax.set_ylabel("bytes")
    ax.set_title("Target 4 — actual files versus hypothetical packed weights")
    ax.grid(alpha=0.2); ax.legend(fontsize=8)
    paths.append(_save(fig, folder, "storage_by_weight_bits.png"))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    axes[0].scatter(archive_bytes, accuracy, c=[COLORS[b] for b in BITS], s=60)
    for b, xx, yy in zip(BITS, archive_bytes, accuracy): axes[0].annotate(f"{b}-bit", (xx, yy), xytext=(4, 4), textcoords="offset points", fontsize=8)
    axes[0].set_xlabel("measured NPZ archive bytes"); axes[0].set_title("Actual archive size")
    axes[1].scatter(theoretical, accuracy, c=[COLORS[b] for b in BITS], s=60)
    for b, xx, yy in zip(BITS, theoretical, accuracy): axes[1].annotate(f"{b}-bit", (xx, yy), xytext=(4, 4), textcoords="offset points", fontsize=8)
    axes[1].set_xlabel("theoretical packed weight-only bytes"); axes[1].set_title("Estimate; not implemented")
    for ax in axes:
        ax.set_ylabel("held-out accuracy (%)")
        ax.grid(alpha=0.2)
    fig.suptitle("Target 4 — accuracy versus actual and theoretical storage")
    paths.append(_save(fig, folder, "accuracy_vs_storage.png"))

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for bits in BITS:
        out = data["outputs"][bits]
        xx, yy = out["agreement"] * 100, out["accuracy"] * 100
        ax.scatter(xx, yy, s=70, color=COLORS[bits], label=f"{bits}-bit")
        ax.annotate(f"{bits}-bit", (xx, yy), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("agreement with float predictions (%)")
    ax.set_ylabel("correct held-out labels (%)")
    ax.set_title("Target 4 — prediction agreement versus task accuracy")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    paths.append(_save(fig, folder, "accuracy_vs_float_agreement.png"))
    return paths


def _generate_targets_3_4():
    data = load_evidence()
    data["float_archive_bytes"] = (ROOT / "artifacts/models/model_float.npz").stat().st_size
    activation_rows, weight_rows, class_rows, storage_rows = save_plot_data(data)
    target3_plots = plot_target_3(data, activation_rows, weight_rows)
    target4_plots = plot_target_4(data, activation_rows, weight_rows, class_rows, storage_rows)

    manifests = {
        "target_3": {"team": TEAM, "calibration_windows": 300, "held_out_windows": 120, "plots": target3_plots},
        "target_4": {"team": TEAM, "held_out_windows": 120, "weight_bits": list(BITS), "plots": target4_plots},
    }
    for target, manifest in manifests.items():
        folder = ROOT / "artifacts" / target
        manifest["plot_data"] = [
            "per_window_predictions.csv" if target == "target_3" else "per_class_accuracy.csv",
            "activation_calibration_coverage.csv" if target == "target_3" else "weight_error_by_bits.csv",
            "storage_comparison.csv" if target == "target_4" else "",
        ]
        manifest["plot_data"] = [item for item in manifest["plot_data"] if item]
        (folder / "plot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Target 3: generated {len(target3_plots)} plots under artifacts/target_3/plots")
    print(f"Target 4: generated {len(target4_plots)} plots under artifacts/target_4/plots")
    print("All loaded predictions and confusion matrices match the saved target evidence.")



# Project-wide plot builders for Targets 1, 2, and 5–9.
def _folder(target: int) -> Path:
    path = ROOT / "artifacts" / f"target_{target}" / "plots"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_all(fig, target: int, filename: str) -> str:
    path = _folder(target) / filename
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path.relative_to(ROOT).as_posix()


def _write_csv_all(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_manifest(target: int, plots: list[str], data: list[str], extra: dict | None = None) -> None:
    manifest = {"target": target, "team": TEAM, "plots": plots, "plot_data": data}
    if extra:
        manifest.update(extra)
    path = ROOT / "artifacts" / f"target_{target}" / "plot_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _confusion_all(labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    matrix = np.zeros((len(GESTURES), len(GESTURES)), dtype=np.int32)
    np.add.at(matrix, (labels, predictions), 1)
    return matrix


def _plot_confusion_all(ax, matrix: np.ndarray, title: str, vmax: int = 20):
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
    ax.set_title(title)
    ax.set_xticks(range(len(GESTURES)), GESTURES, rotation=45, ha="right")
    ax.set_yticks(range(len(GESTURES)), GESTURES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for row in range(len(GESTURES)):
        for col in range(len(GESTURES)):
            color = "white" if matrix[row, col] > vmax * 0.55 else "#202020"
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color=color, fontsize=7)
    return image


def _load_results():
    return {
        name: json.loads((ROOT / "artifacts" / "target_6" / f"results_{name}.json").read_text(encoding="utf-8"))
        for name in MODEL_NAMES
    }


def _load_qat_outputs(data: dict) -> tuple[dict, dict]:
    """Recreate QAT predictions with the same int_forward path used by Target 3/4."""
    saved = json.loads((ROOT / "artifacts/target_5/qat_results.json").read_text(encoding="utf-8"))
    saved_by_bits = {int(row["bits"]): row for row in saved["results"]}
    outputs = {}
    for bits in BITS:
        archive_path = ROOT / "artifacts" / "models" / f"model_qat{bits}.npz"
        with np.load(archive_path, allow_pickle=False) as archive:
            layers = _load_int_layers(archive)
            scores = _int_forward(layers, _quantise_input(data["xtest"], layers[0]["in_scale"]))
        predictions = scores.argmax(axis=1)
        row = saved_by_bits[bits]
        correct = int(np.count_nonzero(predictions == data["ytest"]))
        agreement = int(np.count_nonzero(predictions == data["float_predictions"]))
        if correct != row["qat_correct"] or agreement != row["qat_float_agreement"]:
            raise ValueError(f"QAT{bits} predictions do not reproduce the saved Target 5 results")
        outputs[bits] = {
            "scores": scores,
            "predictions": predictions,
            "matrix": _confusion_all(data["ytest"], predictions),
            "accuracy": correct / len(data["ytest"]),
            "agreement": agreement / len(data["ytest"]),
        }
    return outputs, saved


def plot_target_1() -> tuple[list[str], list[str]]:
    from team_motion import get_window, train_list

    examples: dict[str, list[np.ndarray]] = {gesture: [] for gesture in GESTURES}
    for wid, gesture in train_list(TEAM):
        examples[gesture].append(get_window(TEAM, wid).astype(np.float32))
    raw = {gesture: np.stack(windows) for gesture, windows in examples.items()}
    seconds = np.arange(100) / 50.0
    feature_rows = []
    acc_profiles, gyro_profiles = {}, {}
    acc_rms, gyro_rms = {}, {}
    channel_activity = {"acc": [], "gyro": []}
    correlation_matrices = {}

    for gesture in GESTURES:
        windows = raw[gesture]
        acc = windows[:, :, :3] / np.float32(8192.0)
        gyro = windows[:, :, 3:] / np.float32(65.5)
        acc_mag = np.linalg.norm(acc, axis=2)
        gyro_mag = np.linalg.norm(gyro, axis=2)
        acc_profiles[gesture] = (acc_mag.mean(axis=0), np.quantile(acc_mag, [0.25, 0.75], axis=0))
        gyro_profiles[gesture] = (gyro_mag.mean(axis=0), np.quantile(gyro_mag, [0.25, 0.75], axis=0))
        acc_centered = acc - acc.mean(axis=1, keepdims=True)
        acc_rms[gesture] = np.sqrt(np.mean(np.sum(acc_centered ** 2, axis=2), axis=1))
        gyro_rms[gesture] = np.sqrt(np.mean(np.sum(gyro ** 2, axis=2), axis=1))
        channel_activity["acc"].append(acc.std(axis=1).mean(axis=0))
        channel_activity["gyro"].append(gyro.std(axis=1).mean(axis=0))
        centered = windows - windows.mean(axis=1, keepdims=True)
        correlation_matrices[gesture] = np.corrcoef(centered.reshape(-1, 6), rowvar=False)
        for a, g in zip(acc_rms[gesture], gyro_rms[gesture]):
            feature_rows.append({"gesture": gesture, "accel_dynamic_rms_g": float(a), "gyro_rms_deg_s": float(g)})

    plots = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    for gesture in GESTURES:
        color = CLASS_COLORS[gesture]
        mean, q = acc_profiles[gesture]
        axes[0].plot(seconds, mean, color=color, linewidth=1.5, label=gesture)
        axes[0].fill_between(seconds, q[0], q[1], color=color, alpha=0.12)
        mean, q = gyro_profiles[gesture]
        axes[1].plot(seconds, mean, color=color, linewidth=1.5, label=gesture)
        axes[1].fill_between(seconds, q[0], q[1], color=color, alpha=0.12)
    axes[0].set_title("Acceleration magnitude")
    axes[0].set_ylabel("g")
    axes[1].set_title("Gyroscope magnitude")
    axes[1].set_ylabel("degrees/s")
    for ax in axes:
        ax.set_xlabel("time (s)")
        ax.grid(alpha=0.2)
    axes[1].legend(frameon=False, ncol=2, fontsize=8)
    fig.suptitle("Target 1 — Team 24 training-window motion profiles (median band: 25th–75th percentile)")
    plots.append(_save_all(fig, 1, "class_motion_profiles.png"))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    x = np.arange(len(GESTURES))
    for ax, key, labels, title, unit in (
        (axes[0], "acc", ["ax", "ay", "az"], "Acceleration axis variation", "within-window SD (g)"),
        (axes[1], "gyro", ["gx", "gy", "gz"], "Gyroscope axis variation", "within-window SD (degrees/s)"),
    ):
        values = np.asarray(channel_activity[key])
        image = ax.imshow(values, aspect="auto", cmap="magma")
        ax.set_title(title)
        ax.set_xticks(range(3), labels)
        ax.set_yticks(x, GESTURES)
        for r in range(values.shape[0]):
            for c in range(values.shape[1]):
                ax.text(c, r, f"{values[r,c]:.2f}", ha="center", va="center", color="white", fontsize=8)
        fig.colorbar(image, ax=ax, shrink=0.82, label=unit)
    fig.suptitle("Target 1 — class and channel activity relationship (100 windows per gesture)")
    plots.append(_save_all(fig, 1, "class_channel_activity.png"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for ax, values, title, ylabel in (
        (axes[0], acc_rms, "Dynamic acceleration", "RMS about each window's mean (g)"),
        (axes[1], gyro_rms, "Angular rate", "RMS magnitude (degrees/s)"),
    ):
        series = [values[gesture] for gesture in GESTURES]
        ax.boxplot(series, tick_labels=GESTURES, patch_artist=True,
                   boxprops={"facecolor": "#9ecae1", "alpha": 0.75}, medianprops={"color": "#333333"},
                   flierprops={"marker": ".", "markersize": 2, "alpha": 0.35})
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Target 1 — distribution of window-level movement features")
    plots.append(_save_all(fig, 1, "window_feature_distributions.png"))

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    for ax, gesture in zip(axes.flat, GESTURES):
        corr = correlation_matrices[gesture]
        image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_title(gesture)
        ax.set_xticks(range(6), ["ax", "ay", "az", "gx", "gy", "gz"], rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(6), ["ax", "ay", "az", "gx", "gy", "gz"], fontsize=7)
    fig.colorbar(image, ax=axes, shrink=0.8, label="within-window Pearson correlation")
    fig.suptitle("Target 1 — within-window channel relationships by gesture (train split)")
    plots.append(_save_all(fig, 1, "channel_correlation_by_gesture.png"))

    _write_csv_all(ROOT / "artifacts/target_1/window_features.csv", feature_rows)
    return plots, ["window_features.csv"]


def plot_target_2(data: dict) -> tuple[list[str], list[str]]:
    matrix = data["float_matrix"]
    recall = np.diag(matrix) / matrix.sum(axis=1) * 100
    plots = []
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
    image = _plot_confusion(axes[0], matrix, "Float model confusion (n = 120)", vmax=20)
    fig.colorbar(image, ax=axes[0], shrink=0.82, label="windows")
    bars = axes[1].bar(GESTURES, recall, color=[CLASS_COLORS[g] for g in GESTURES])
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("correct windows (%) — 20 per class")
    axes[1].set_title("Per-class recall")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].grid(axis="y", alpha=0.2)
    for bar, correct in zip(bars, np.diag(matrix)):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{int(correct)}/20", ha="center", fontsize=8)
    fig.suptitle("Target 2 — baseline accuracy and error relationships")
    plots.append(_save_all(fig, 2, "confusion_and_class_recall.png"))

    layer_sizes = [(600, 64), (64, 32), (32, 6)]
    params = np.asarray([a * b + b for a, b in layer_sizes])
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    bars = ax.bar(["Input → hidden 1", "Hidden 1 → hidden 2", "Hidden 2 → output"], params,
                  color=["#4c78a8", "#f58518", "#54a24b"])
    ax.set_ylabel("float32 parameters (weights + biases)")
    ax.set_title(f"Target 2 — parameter allocation ({int(params.sum()):,} total)")
    ax.tick_params(axis="x", rotation=18)
    ax.grid(axis="y", alpha=0.2)
    for bar, count in zip(bars, params):
        ax.text(bar.get_x() + bar.get_width() / 2, count + 450, f"{int(count):,} ({100*count/params.sum():.1f}%)", ha="center", fontsize=8)
    plots.append(_save_all(fig, 2, "parameter_breakdown.png"))
    rows = [{"layer": i, "inputs": a, "outputs": b, "weights": a*b, "biases": b, "parameters": a*b+b,
             "parameter_percent": (a*b+b)/int(params.sum())} for i, (a, b) in enumerate(layer_sizes)]
    _write_csv_all(ROOT / "artifacts/target_2/parameter_breakdown.csv", rows)
    return plots, ["parameter_breakdown.csv", "confusion_matrix.csv"]


def plot_target_5(data: dict, qat: dict, qat_saved: dict) -> tuple[list[str], list[str]]:
    saved_by_bits = {int(row["bits"]): row for row in qat_saved["results"]}
    ptq_saved = {int(row["bits"]): row for row in data["results"]["results"]}
    archive_float = (ROOT / "artifacts/models/model_float.npz").stat().st_size
    ptq_archive = [int(ptq_saved[b]["archive_bytes"]) for b in BITS]
    qat_archive = [(ROOT / "artifacts" / "models" / f"model_qat{b}.npz").stat().st_size for b in BITS]
    ptq_accuracy = [data["outputs"][b]["accuracy"] * 100 for b in BITS]
    qat_accuracy = [qat[b]["accuracy"] * 100 for b in BITS]
    ptq_agreement = [data["outputs"][b]["agreement"] * 100 for b in BITS]
    qat_agreement = [qat[b]["agreement"] * 100 for b in BITS]
    x = np.arange(len(BITS))
    width = 0.35
    plots = []

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, pvals, qvals, title, ylabel, ylim in (
        (axes[0], ptq_accuracy, qat_accuracy, "Held-out correctness", "accuracy (%)", (0, 105)),
        (axes[1], ptq_agreement, qat_agreement, "Top-1 agreement with float", "matching predictions (%)", (50, 105)),
    ):
        ax.bar(x-width/2, pvals, width, label="PTQ", color="#4c78a8")
        ax.bar(x+width/2, qvals, width, label="QAT", color="#f58518")
        ax.set_xticks(x, [str(b) for b in BITS])
        ax.set_xlabel("nominal weight bits")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False)
    axes[0].axhline(data["float_accuracy"]*100, color="#555555", linestyle="--", linewidth=1, label="float baseline")
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].plot(x, ptq_archive, marker="o", label="PTQ NPZ", color="#4c78a8")
    axes[2].plot(x, qat_archive, marker="s", linestyle="--", label="QAT NPZ", color="#f58518")
    axes[2].axhline(archive_float, color="#555555", linestyle=":", label="float NPZ")
    axes[2].set_xticks(x, [str(b) for b in BITS])
    axes[2].set_xlabel("nominal weight bits")
    axes[2].set_ylabel("actual archive bytes")
    axes[2].set_title("Stored file size")
    axes[2].grid(alpha=0.2)
    axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle("Target 5 — QAT effects on accuracy, float agreement, and actual storage")
    plots.append(_save_all(fig, 5, "ptq_qat_accuracy_agreement_storage.png"))

    deltas = np.zeros((len(BITS), len(GESTURES)), dtype=np.int32)
    rows = []
    for row_i, bits in enumerate(BITS):
        pmat = data["outputs"][bits]["matrix"]
        qmat = qat[bits]["matrix"]
        deltas[row_i] = np.diag(qmat) - np.diag(pmat)
        for col_i, gesture in enumerate(GESTURES):
            rows.append({"weight_bits": bits, "gesture": gesture,
                         "ptq_correct": int(np.diag(pmat)[col_i]), "qat_correct": int(np.diag(qmat)[col_i]),
                         "qat_minus_ptq_correct": int(deltas[row_i, col_i])})
    limit = max(1, int(np.abs(deltas).max()))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    image = ax.imshow(deltas, cmap="RdYlGn", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(GESTURES)), GESTURES)
    ax.set_yticks(range(len(BITS)), [f"{b}-bit" for b in BITS])
    ax.set_title("Target 5 — QAT minus PTQ correct windows by class (20 examples/class)")
    for r in range(deltas.shape[0]):
        for c in range(deltas.shape[1]):
            ax.text(c, r, f"{deltas[r,c]:+d}", ha="center", va="center", color="#202020", fontsize=9)
    fig.colorbar(image, ax=ax, label="change in correct windows")
    plots.append(_save_all(fig, 5, "classwise_qat_gain.png"))
    _write_csv_all(ROOT / "artifacts/target_5/classwise_comparison.csv", rows)

    fig, axes = plt.subplots(1, len(BITS), figsize=(17, 4.4))
    image = None
    for ax, bits in zip(axes, BITS):
        image = _plot_confusion_all(ax, qat[bits]["matrix"], f"QAT {bits}-bit", vmax=20)
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
    fig.colorbar(image, ax=axes, shrink=0.78, label="held-out windows")
    fig.suptitle("Target 5 — QAT confusion matrices (rows=true, columns=predicted)")
    plots.append(_save_all(fig, 5, "qat_confusion_matrices.png"))
    return plots, ["qat_results.csv", "classwise_comparison.csv", "confusion_matrix_qat2.csv"]


def plot_target_6(data: dict, results: dict) -> tuple[list[str], list[str]]:
    y = data["ytest"]
    plots = []
    parity_rows = []
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(MODEL_NAMES))
    width = 0.23
    for j, kernel in enumerate(KERNELS):
        values = []
        for name in MODEL_NAMES:
            row = results[name]["host_parity"].get(kernel)
            values.append(np.nan if row is None else row["matches"] / row["total"] * 100)
            if row is not None:
                parity_rows.append({"model": name, "kernel": kernel, "host_reference_matches": row["matches"],
                                    "total": row["total"], "agreement_percent": 100*row["matches"]/row["total"]})
        bars = ax.bar(x + (j - 1) * width, values, width, label=kernel.upper() if kernel != "c" else "C",
                      color={"c": "#4c78a8", "ansi": "#f58518", "simd": "#54a24b"}[kernel])
        for bar, value in zip(bars, values):
            if np.isfinite(value) and value < 99.99:
                matches = int(round(value * 1.2))
                ax.text(bar.get_x()+bar.get_width()/2, value+0.4, str(matches), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, ["Float", "PTQ8", "PTQ2", "QAT2"])
    ax.set_ylim(85, 103)
    ax.set_ylabel("agreement with NumPy C reference (%)")
    ax.set_title("Target 6 — board kernel answers against the host reference")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, ncols=3)
    plots.append(_save_all(fig, 6, "kernel_reference_agreement.png"))

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    image = None
    confusion_rows = []
    for ax, name in zip(axes.flat, MODEL_NAMES):
        pred = np.asarray(results[name]["answers"]["c"], dtype=np.int32)
        matrix = _confusion_all(y, pred)
        confusion_rows.extend({"model": name, "true_class": GESTURES[r], "predicted_class": GESTURES[c],
                               "count": int(matrix[r,c])} for r in range(6) for c in range(6))
        image = _plot_confusion_all(ax, matrix, f"{name.upper() if name != 'float' else 'Float'} C-kernel", vmax=20)
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
    fig.colorbar(image, ax=axes, shrink=0.78, label="held-out windows")
    fig.suptitle("Target 6 — board confusion matrices (rows=true, columns=predicted)")
    plots.append(_save_all(fig, 6, "board_confusion_matrices.png"))
    _write_csv_all(ROOT / "artifacts/target_6/kernel_reference_agreement.csv", parity_rows)
    _write_csv_all(ROOT / "artifacts/target_6/board_confusion_long.csv", confusion_rows)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    for ax, name in zip(axes.flat, MODEL_NAMES):
        result = results[name]
        scores = np.asarray(result["scores"], dtype=np.float32)
        ordered = np.sort(scores, axis=1)
        margins = ordered[:, -1] - ordered[:, -2]
        correct = np.asarray(result["answers"]["c"]) == y
        rng = np.random.default_rng(600 + len(name))
        for flag, xpos, color, label in ((True, 0, "#54a24b", "correct"), (False, 1, "#e45756", "incorrect")):
            vals = margins[correct == flag]
            jitter = rng.uniform(-0.08, 0.08, len(vals))
            ax.scatter(np.full(len(vals), xpos) + jitter, vals, s=15, alpha=0.6, color=color, label=f"{label} (n={len(vals)})")
            if len(vals):
                ax.plot([xpos-0.18, xpos+0.18], [np.median(vals)]*2, color="#222222", linewidth=2)
        ax.set_xticks([0, 1], ["correct", "incorrect"])
        ax.set_ylabel("top-1 minus top-2 score (model units)")
        ax.set_title(name.upper() if name != "float" else "Float")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Target 6 — score margin versus board correctness (scales are model-specific)")
    plots.append(_save_all(fig, 6, "score_margin_vs_correctness.png"))
    return plots, ["board_accuracy.csv", "kernel_reference_agreement.csv", "board_confusion_long.csv"]


def _bench_rows(results: dict) -> list[dict]:
    return [{"model": name, **row} for name in MODEL_NAMES for row in results[name]["bench"]]


def plot_target_7(results: dict) -> tuple[list[str], list[str]]:
    rows = _bench_rows(results)
    plots = []
    x = np.arange(len(PLACEMENTS))
    for cold in (0, 1):
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
        for ax, name in zip(axes.flat, MODEL_NAMES):
            for kernel in results[name]["info"]["kernels"].split(","):
                values = []
                for place in PLACEMENTS:
                    match = [r["avg_us"] for r in results[name]["bench"]
                             if r["place"] == place and r["kernel"] == kernel and r["cold"] == cold]
                    values.append(match[0] if match else np.nan)
                ax.plot(x, values, marker="o", label=kernel.upper() if kernel != "c" else "C")
            ax.set_xticks(x, [p.upper() for p in PLACEMENTS])
            ax.set_ylabel("average inference time (µs)")
            ax.set_title(name.upper() if name != "float" else "Float")
            ax.grid(alpha=0.2)
            ax.legend(frameon=False, fontsize=8)
        fig.suptitle(f"Target 7 — {'cold' if cold else 'warm'} timing across weight placements")
        plots.append(_save_all(fig, 7, f"placement_{'cold' if cold else 'warm'}_latency.png"))

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    delta_rows = []
    for ax, name in zip(axes.flat, MODEL_NAMES):
        kernels = results[name]["info"]["kernels"].split(",")
        for kernel in kernels:
            pct = []
            for place in PLACEMENTS:
                warm = next(r["avg_us"] for r in results[name]["bench"] if r["place"]==place and r["kernel"]==kernel and r["cold"]==0)
                cold = next(r["avg_us"] for r in results[name]["bench"] if r["place"]==place and r["kernel"]==kernel and r["cold"]==1)
                change = 100 * (cold - warm) / warm
                pct.append(change)
                delta_rows.append({"model":name,"kernel":kernel,"place":place,"warm_avg_us":warm,"cold_avg_us":cold,"cold_change_percent":change})
            ax.plot(x, pct, marker="o", label=kernel.upper() if kernel != "c" else "C")
        ax.axhline(0, color="#555555", linewidth=1)
        ax.set_xticks(x, [p.upper() for p in PLACEMENTS])
        ax.set_ylabel("cold minus warm (%)")
        ax.set_title(name.upper() if name != "float" else "Float")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Target 7 — cold-cache timing change relative to warm runs")
    plots.append(_save_all(fig, 7, "cold_warm_percentage_change.png"))

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    positions = np.arange(len(MODEL_NAMES))
    width = 0.34
    sram_pct, psram_pct = [], []
    fit_rows = []
    for name in MODEL_NAMES:
        info = results[name]["info"]
        needed = info["model_bytes"] + 96  # mlpPlace alignment allowance for 3 weight/bias layer pairs
        sram_pct.append(100 * needed / info["sram_largest"])
        psram_pct.append(100 * needed / info["psram_largest"])
        fit_rows.extend([
            {"model":name,"placement":"sram","model_bytes":info["model_bytes"],"alignment_allowance_bytes":96,
             "largest_free_block_bytes":info["sram_largest"],"block_used_percent":100*needed/info["sram_largest"],"place_succeeded":True},
            {"model":name,"placement":"psram","model_bytes":info["model_bytes"],"alignment_allowance_bytes":96,
             "largest_free_block_bytes":info["psram_largest"],"block_used_percent":100*needed/info["psram_largest"],"place_succeeded":True},
        ])
    ax.bar(positions-width/2, sram_pct, width, label="SRAM largest block", color="#4c78a8")
    ax.bar(positions+width/2, psram_pct, width, label="PSRAM largest block", color="#f58518")
    ax.set_xticks(positions, ["Float","PTQ8","PTQ2","QAT2"])
    ax.set_ylabel("aligned weight copy / largest free block (%)")
    ax.set_title("Target 7 — placement capacity used by each model")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    for i, vals in enumerate(zip(sram_pct, psram_pct)):
        for j, val in enumerate(vals):
            ax.text(positions[i]+(j-.5)*width, val+0.8, f"{val:.1f}%", ha="center", fontsize=8)
    plots.append(_save_all(fig, 7, "placement_capacity.png"))
    _write_csv_all(ROOT / "artifacts/target_7/placement_summary.csv", rows)
    _write_csv_all(ROOT / "artifacts/target_7/cold_warm_change.csv", delta_rows)
    _write_csv_all(ROOT / "artifacts/target_7/placement_capacity.csv", fit_rows)
    return plots, ["placement_summary.csv", "cold_warm_change.csv", "placement_capacity.csv"]


def plot_target_8(results: dict) -> tuple[list[str], list[str]]:
    models = ("ptq8", "ptq2", "qat2")
    rows = []
    plots = []
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), sharey=True)
    for ax, place in zip(axes, PLACEMENTS):
        positions = np.arange(len(models))
        width = 0.24
        for j, kernel in enumerate(KERNELS):
            speedups = []
            for name in models:
                warm = {r["kernel"]: r["avg_us"] for r in results[name]["bench"]
                        if r["place"]==place and r["cold"]==0}
                value = warm["c"] / warm[kernel]
                speedups.append(value)
                rows.append({"model":name,"place":place,"kernel":kernel,"warm_avg_us":warm[kernel],"speedup_vs_c":value})
            ax.bar(positions+(j-1)*width, speedups, width, label=kernel.upper() if kernel!="c" else "C",
                   color={"c":"#4c78a8","ansi":"#f58518","simd":"#54a24b"}[kernel])
        ax.axhline(1, color="#555555", linestyle=":", linewidth=1)
        ax.set_xticks(positions, [m.upper() for m in models])
        ax.set_title(place.upper())
        ax.set_ylabel("warm speed-up relative to C")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Target 8 — ESP-NN kernel speed-up by placement")
    plots.append(_save_all(fig, 8, "kernel_speedups.png"))

    accuracy = np.asarray([[results[n]["accuracy"][k]*100 for k in KERNELS] for n in models])
    agreement = np.asarray([[np.mean(np.asarray(results[n]["answers"][k]) == np.asarray(results[n]["answers"]["c"]))*100
                             for k in KERNELS] for n in models])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7))
    for ax, values, title, label in (
        (axes[0], accuracy, "Accuracy", "held-out accuracy (%)"),
        (axes[1], agreement, "Agreement with C answers", "matching C answers (%)"),
    ):
        image = ax.imshow(values, cmap="viridis" if title=="Accuracy" else "Blues", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(3), ["C", "ANSI", "SIMD"])
        ax.set_yticks(range(3), [m.upper() for m in models])
        ax.set_title(title)
        for r in range(3):
            for c in range(3):
                ax.text(c,r,f"{values[r,c]:.1f}%",ha="center",va="center",color="white" if values[r,c]<60 else "#161616",fontsize=8)
        fig.colorbar(image, ax=ax, shrink=0.82, label=label)
    fig.suptitle("Target 8 — kernel speed does not imply identical top-1 answers")
    plots.append(_save_all(fig, 8, "kernel_accuracy_and_agreement.png"))

    _write_csv_all(ROOT / "artifacts/target_8/kernel_summary.csv", rows)
    return plots, ["kernel_summary.csv"]


def plot_target_9(data: dict, qat: dict, results: dict) -> tuple[list[str], list[str]]:
    qat_saved = json.loads((ROOT / "artifacts/target_5/qat_results.json").read_text(encoding="utf-8"))
    entries = [{"model":"float","family":"float","bits":32,"host_accuracy":data["float_accuracy"],
                "archive_bytes":(ROOT/"artifacts/models/model_float.npz").stat().st_size}]
    for family in ("ptq", "qat"):
        for bits in BITS:
            accuracy = data["outputs"][bits]["accuracy"] if family == "ptq" else qat[bits]["accuracy"]
            path = ROOT / "artifacts" / "models" / f"model_{family}{bits}.npz"
            entries.append({"model":f"{family}{bits}","family":family,"bits":bits,"host_accuracy":accuracy,
                            "archive_bytes":path.stat().st_size})

    board_results = dict(results)
    for result_path in (ROOT / "artifacts/target_9/board").glob("results_*.json"):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        board_results[result["model"]] = result
    board_names = [entry["model"] for entry in entries]
    board_rows = []
    for name in board_names:
        if name not in board_results:
            raise FileNotFoundError(f"Missing Target 9 board result for {name}")
        result = board_results[name]
        warm = [row for row in result["bench"] if row["cold"] == 0]
        fastest = min(warm, key=lambda row: row["avg_us"])
        entry = next(row for row in entries if row["model"] == name)
        entry.update({"board_measured":True,"firmware_model_bytes":result["info"]["model_bytes"],
                      "best_board_kernel":fastest["kernel"],"best_board_placement":fastest["place"],
                      "best_board_warm_us":fastest["avg_us"],"board_accuracy_at_best":result["accuracy"][fastest["kernel"]],
                      "board_host_parity_at_best":result["host_parity"][fastest["kernel"]]["matches"]})
        for kernel in KERNELS:
            entry[f"board_{kernel}_accuracy"] = result["accuracy"].get(kernel, "")
            entry[f"host_reference_{kernel}_matches"] = result["host_parity"].get(kernel, {}).get("matches", "")
        board_rows.append(entry)
    for entry in entries:
        entry.setdefault("board_measured",False)
        entry.setdefault("firmware_model_bytes", "")
        entry.setdefault("best_board_kernel", "")
        entry.setdefault("best_board_placement", "")
        entry.setdefault("best_board_warm_us", "")
        entry.setdefault("board_accuracy_at_best", "")
        entry.setdefault("board_host_parity_at_best", "")
        for kernel in KERNELS:
            entry.setdefault(f"board_{kernel}_accuracy", "")
            entry.setdefault(f"host_reference_{kernel}_matches", "")
    fields = ["model","family","bits","host_accuracy","archive_bytes","board_measured","firmware_model_bytes",
              "board_c_accuracy","board_ansi_accuracy","board_simd_accuracy",
              "best_board_kernel","best_board_placement","best_board_warm_us","board_accuracy_at_best","board_host_parity_at_best",
              "host_reference_c_matches","host_reference_ansi_matches","host_reference_simd_matches"]
    _write_csv_all(ROOT / "artifacts/target_9/deployment_comparison.csv", entries, fields)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)
    labels = ["Float"] + [f"PTQ{b}" for b in BITS] + [f"QAT{b}" for b in BITS]
    colors = ["#777777"] + ["#4c78a8"]*5 + ["#f58518"]*5
    acc = np.asarray([e["host_accuracy"]*100 for e in entries])
    bars = axes[0].bar(np.arange(len(entries)), acc, color=colors)
    axes[0].axhline(data["float_accuracy"]*100,color="#333333",linestyle="--",linewidth=1)
    axes[0].set_xticks(np.arange(len(entries)),labels,rotation=45,ha="right")
    axes[0].set_ylabel("held-out host accuracy (%)")
    axes[0].set_ylim(0,105)
    axes[0].set_title("All evaluated model versions")
    axes[0].grid(axis="y",alpha=.2)
    for bar,value in zip(bars,acc): axes[0].text(bar.get_x()+bar.get_width()/2,value+1,f"{value:.1f}",ha="center",fontsize=7)

    sizes=np.asarray([e["archive_bytes"]/1024 for e in entries])
    bars=axes[1].bar(np.arange(len(entries)),sizes,color=colors)
    axes[1].set_xticks(np.arange(len(entries)),labels,rotation=45,ha="right")
    axes[1].set_ylabel("actual NPZ archive size (KiB)")
    axes[1].set_title("Nominal bits do not pack the arrays")
    axes[1].grid(axis="y",alpha=.2)
    for bar,value in zip(bars,sizes): axes[1].text(bar.get_x()+bar.get_width()/2,value+2,f"{value:.1f}",ha="center",fontsize=7)

    ax=axes[2]
    board_entries=[next(e for e in entries if e["model"]==name) for name in board_names]
    latency=np.asarray([e["best_board_warm_us"]/1000 for e in board_entries])
    accuracy=np.asarray([e["board_accuracy_at_best"]*100 for e in board_entries])
    marker_sizes=np.asarray([45+e["firmware_model_bytes"]/900 for e in board_entries])
    positions=np.arange(len(board_entries))
    points=ax.scatter(latency,positions,c=accuracy,s=marker_sizes,cmap="viridis",vmin=60,vmax=100,alpha=.88)
    ax.set_yticks(positions,[e["model"].upper() if e["model"]!="float" else "Float" for e in board_entries])
    ax.invert_yaxis()
    ax.set_xlabel("fastest measured warm board inference (ms)")
    ax.set_ylabel("model candidate")
    ax.set_title("Board latency by candidate\ncolor = accuracy; area = firmware bytes")
    ax.set_xlim(0.65, 2.5)
    ax.grid(axis="x",alpha=.2)
    fig.colorbar(points,ax=ax,pad=.02,label="board accuracy (%)")
    for i,(xx,yy) in enumerate(zip(latency,accuracy)):
        ax.annotate(f"{yy:.1f}%",(xx,positions[i]),xytext=(9,0),textcoords="offset points",va="center",fontsize=7)
    fig.suptitle("Target 9 — accuracy, stored size, and board latency")
    plots=[_save_all(fig,9,"deployment_tradeoffs.png")]
    return plots,["deployment_comparison.csv"]


def main() -> None:
    data = load_evidence()
    data["float_archive_bytes"] = (ROOT / "artifacts/models/model_float.npz").stat().st_size
    activation_rows, weight_rows, class_rows, storage_rows = save_plot_data(data)
    p3 = plot_target_3(data, activation_rows, weight_rows)
    p4 = plot_target_4(data, activation_rows, weight_rows, class_rows, storage_rows)
    qat, qat_saved = _load_qat_outputs(data)
    results = _load_results()
    plans = {
        1: (*plot_target_1(), {"train_windows_per_gesture": 100, "sample_rate_hz": 50}),
        2: (*plot_target_2(data), {"held_out_windows": 120}),
        5: (*plot_target_5(data, qat, qat_saved), {"held_out_windows": 120, "weight_bits": list(BITS)}),
        6: (*plot_target_6(data, results), {"held_out_windows": 120, "models": list(MODEL_NAMES)}),
        7: (*plot_target_7(results), {"models": list(MODEL_NAMES), "placements": list(PLACEMENTS)}),
        8: (*plot_target_8(results), {"models": ["ptq8", "ptq2", "qat2"], "kernels": list(KERNELS)}),
        9: (*plot_target_9(data, qat, results),
            {"board_measured_models": ["float", *[f"ptq{b}" for b in BITS], *[f"qat{b}" for b in BITS]]}),
    }
    _write_manifest(3, p3, ["per_window_predictions.csv", "activation_calibration_coverage.csv"],
                    {"calibration_windows":300,"held_out_windows":120})
    _write_manifest(4, p4, ["per_class_accuracy.csv", "weight_error_by_bits.csv", "storage_comparison.csv"],
                    {"held_out_windows":120,"weight_bits":list(BITS)})
    for target, (plots, plot_data, extra) in plans.items():
        _write_manifest(target, plots, plot_data, extra)
        print(f"Target {target}: generated {len(plots)} plots")
    print(f"Target 3: generated {len(p3)} plots; Target 4: generated {len(p4)} plots")
    print("All plot inputs were loaded from deterministic Team 24 data and saved result files.")


if __name__ == "__main__":
    main()
