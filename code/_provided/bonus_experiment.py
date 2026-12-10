"""Provided two-frame brightness experiment for the optional ZNCC bonus."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from .evaluation import evaluation_mask, disparity_metrics, pool_metrics
from .sequence_io import write_json
from .visualization import colorize, finish
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONDITIONS = [("original", 1., 0., "Original right image"),
              ("darker", .6, 0., "Darker right: 0.6 R"),
              ("brighter", .6, .35, "Brighter right: 0.6 R + 0.35")]


def _figure(frame, seq, panels, path):
    fig, axes = plt.subplots(3, 3, figsize=(15, 8.4), layout="constrained")
    for row, (condition, gain, offset, label) in enumerate(CONDITIONS):
        selected = [p for p in panels if p["condition"] == condition]
        axes[row, 0].imshow(selected[0]["right"], cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_title(label, fontsize=11)
        for col, method in [(1, "ssd"), (2, "zncc")]:
            p = next(p for p in selected if p["method"] == method)
            q, m = p["prediction"], p["filtered"]
            axes[row, col].imshow(colorize(q["d_left"], 0, seq.d_max, valid=q["keep"]))
            axes[row, col].set_title(
                f'{method.upper()} | MAE {m["mae_px"]:.2f} px | coverage {m["coverage_percent"]:.1f}%\n'
                f'Bad > 2 px or missing: {m["bad2_all_percent"]:.1f}%', fontsize=9)
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle(f'Source {frame.source_frame}: right-image brightness changes\n'
                 'Same left image, 9 x 9 windows and left-right check; no clipping', fontsize=14)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, seq.d_max), cmap="turbo"),
                      ax=list(axes[:, 1:].flat), orientation="horizontal", fraction=.025, pad=.02)
    bar.set_label("Disparity (pixels); dark = invalid or rejected", fontsize=10)
    finish(fig, path)


def run_bonus(seq, stereo, out, predict_pair):
    """Run fixed public frames; all quantitative comparisons share eligibility.

    The caller supplies its ordinary pair_prediction function. The experiment
    therefore uses the submitted SSD/LR functions and optional ZNCC cost.
    Geometry/reconstruction functions are not needed for this bonus output.
    """
    directory = Path(out) / "bonus"
    directory.mkdir(parents=True, exist_ok=True)
    all_rows, figures = [], []
    for source in [190, 214]:
        index = next(i for i, e in enumerate(seq.frames) if e["source_frame"] == source)
        frame = seq.load(index)
        mask, truth = evaluation_mask(frame, seq)
        original = frame.right_gray.copy()
        panels = []
        try:
            for condition, gain, offset, label in CONDITIONS:
                right = (gain * original.astype(np.float64) + offset).astype(np.float32)
                assert right.min() >= 0 and right.max() <= 1
                frame.right_gray = right
                for method in ["ssd", "zncc"]:
                    q = predict_pair(frame, seq, 9, stereo, out, method=method)
                    filtered = disparity_metrics(q["d_left"], q["keep"], truth, mask)
                    row = {"source_frame": source, "condition": condition,
                           "gain": gain, "offset": offset, "method": method,
                           "window_size": 9, "filtered": filtered,
                           "matching_seconds": float(q["matching_seconds"])}
                    all_rows.append(row)
                    panels.append({**row, "prediction": q, "right": right})
                    pred_dir = directory / "predictions"
                    pred_dir.mkdir(exist_ok=True)
                    np.savez_compressed(pred_dir / f'{source:06d}_{condition}_{method}.npz', **q)
            figure = directory / f"brightness_comparison_{source:06d}.png"
            _figure(frame, seq, panels, figure)
            figures.append({"title": f"Brightness comparison | source {source}",
                            "path": f"bonus/{figure.name}",
                            "caption": "Only the right grayscale changes. Integer 9 x 9 SSD and ZNCC use the same left-right check and fixed reference eligibility."})
        finally:
            frame.right_gray = original
    summary = []
    for condition, gain, offset, _ in CONDITIONS:
        for method in ["ssd", "zncc"]:
            rows = [r for r in all_rows if r["condition"] == condition and r["method"] == method]
            summary.append({"condition": condition, "method": method,
                            **pool_metrics([r["filtered"] for r in rows])})
    with (directory / "brightness_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["condition", "method", "mae_px",
                               "coverage_percent", "bad2_all_percent"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary)
    result = {"source_frames": [190, 214], "window_size": 9,
              "left_right_tolerance_px": 1., "right_input_changes":
              [{"condition": c, "gain": a, "offset": b} for c, a, b, _ in CONDITIONS],
              "clipped": False, "input_dtype": "float32", "rows": all_rows,
              "summary": summary, "figures": figures,
              "evaluation_note": "Same fixed eligible pixels across methods and brightness cases. MAE is among valid estimates; coverage and Bad > 2 px including missing use the entire eligible set.",
              "numerical_note": "Positive affine invariance is ideal arithmetic. Float precision, near ties and low-variance rejection can change some winners."}
    write_json(directory / "brightness_metrics.json", result)
    print("Optional ZNCC experiment complete: two panels and brightness_summary.csv.", flush=True)
    return result
