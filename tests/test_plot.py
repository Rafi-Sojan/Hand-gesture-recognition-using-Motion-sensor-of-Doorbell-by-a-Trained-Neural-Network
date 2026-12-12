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


if __name__ == "__main__":
    from _plot_all_targets import main as generate_all_targets

    generate_all_targets()
