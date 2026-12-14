"""Evaluate saved terminal-model weights on their recorded test split."""

import argparse
from pathlib import Path
import csv
import html
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from train_terminal import ARCHIVE, TerminalPredictor, read_cases
from wavelet_operator import Db4Transform2D


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "runs" / "terminal" / "operator.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PLOT_FIELDS = (("Pressure", "MPa", 1.), ("Elastic displacement", "µm", 1000.),
               ("Plastic displacement", "µm", 1000.))


def synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def save_case_plot(case_id, prediction, target, row, plot_dir):
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 3, figsize=(15, 12), layout="constrained")
    try:
        for i, (name, unit, factor) in enumerate(PLOT_FIELDS):
            reference = target[i] * factor
            predicted = prediction[i] * factor
            residual = predicted - reference
            low, high = float(min(reference.min(), predicted.min())), float(max(reference.max(), predicted.max()))
            panels = ((reference, "MATLAB reference", "viridis", low, high),
                      (predicted, "Network prediction", "viridis", low, high))
            for ax, (values, title, cmap, vmin, vmax) in zip(axes[i, :2], panels):
                image = ax.imshow(values, origin="lower", interpolation="nearest", cmap=cmap,
                                  vmin=vmin, vmax=vmax)
                ax.set_title(f"{name} | {title}")
                ax.set_xlabel("grid x")
                ax.set_ylabel("grid y")
                fig.colorbar(image, ax=ax, label=unit, shrink=.82)
            relative_l2 = row[("pressure_relative_l2", "elastic_relative_l2", "plastic_relative_l2")[i]]
            mae = row[("pressure_mae", "elastic_mae_um", "plastic_mae_um")[i]]
            metric_ax = axes[i, 2]
            residual_limit = max(float(np.abs(residual).max()), np.finfo(float).eps)
            image = metric_ax.imshow(residual, origin="lower", interpolation="nearest",
                                     cmap="RdBu_r", vmin=-residual_limit, vmax=residual_limit)
            metric_ax.set_title(f"{name} | Prediction − MATLAB\nMAE {mae:.4g} {unit} | Relative L2 {relative_l2:.2%}")
            metric_ax.set_xlabel("grid x")
            metric_ax.set_ylabel("grid y")
            fig.colorbar(image, ax=metric_ax, label=unit, shrink=.82)
        fig.suptitle(
            f"Case {case_id} | L2: p={row['pressure_relative_l2']:.2%}, "
            f"ue={row['elastic_relative_l2']:.2%}, up={row['plastic_relative_l2']:.2%} | "
            f"prediction={row['prediction_seconds']:.4f} s", fontsize=14)
        fig.savefig(plot_dir / f"case_{case_id:03d}.png", dpi=130)
    finally:
        plt.close(fig)


def write_html(rows, output_html):
    options = "\n".join(
        f'<option value="{i}">Case {row["case_id"]}</option>' for i, row in enumerate(rows))
    payload = json.dumps(rows, ensure_ascii=False)
    page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Test results</title><style>
body{{font:16px system-ui,sans-serif;margin:24px;background:#f4f6f8;color:#18212b}} main{{max-width:1500px;margin:auto}}
.bar{{display:flex;gap:18px;align-items:center;flex-wrap:wrap;background:white;padding:16px;border-radius:10px}}
select{{font-size:16px;padding:8px}} img{{display:block;width:100%;height:auto;margin-top:16px;border-radius:8px;background:white}}
#metrics{{font-variant-numeric:tabular-nums}} .hint{{color:#526170;font-size:14px}}
</style></head><body><main><h1>Test set predictions</h1>
<div class="bar"><label for="case">Select case:</label><select id="case">{options}</select><div id="metrics"></div></div>
<p class="hint">Each row shows MATLAB reference, network prediction, and signed residual (red: prediction higher; blue: prediction lower). MAE and relative L2 summarize each field. Prediction time is the timed model forward pass.</p>
<img id="plot" alt="Selected test case comparison">
<script>const rows={payload}; const selector=document.getElementById('case');
function show(){{const r=rows[Number(selector.value)];document.getElementById('plot').src='test_plots/case_'+String(r.case_id).padStart(3,'0')+'.png';
 document.getElementById('metrics').textContent=`L2 p/ue/up: ${{(100*r.pressure_relative_l2).toFixed(2)}}% / ${{(100*r.elastic_relative_l2).toFixed(2)}}% / ${{(100*r.plastic_relative_l2).toFixed(2)}}% | MAE p/ue/up: ${{r.pressure_mae.toExponential(3)}} MPa / ${{r.elastic_mae_um.toExponential(3)}} / ${{r.plastic_mae_um.toExponential(3)}} µm | ${{r.prediction_seconds.toFixed(4)}} s`;}}
selector.addEventListener('change',show);show();</script></main></body></html>'''
    output_html.write_text(page, encoding="utf-8")


def relative_l2_columns(prediction, target, transform):
    fields = ("pressure", "elastic", "plastic")
    result = {}

    def record(suffix, predicted, reference):
        values = (predicted - reference).flatten(1).norm(dim=1)
        values = values / reference.flatten(1).norm(dim=1).clamp_min(1e-12)
        result.update({f"{field}_{suffix}": value for field, value in zip(fields, values.tolist())})

    record("relative_l2", prediction, target)
    coarse, detail = transform.pyramid(torch.stack((prediction, target)))
    record("approximation_l3_relative_l2", *coarse.unbind(0))
    for level, (bands, _) in enumerate(detail, start=1):
        record(f"detail_l{level}_relative_l2", *bands.unbind(0))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--baseline", type=Path, help="Optional checkpoint evaluated on the same cases.")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--grid", nargs=2, type=int, metavar=("NY", "NX"),
                        help="Native grid of the reference archive. Defaults to the checkpoint grid.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.grid:
        default_dir = args.checkpoint.parent / f"{args.checkpoint.stem}_evaluation_{args.grid[0]}x{args.grid[1]}"
    elif args.checkpoint == CHECKPOINT and not args.baseline:
        default_dir = CHECKPOINT.parent
    else:
        default_dir = args.checkpoint.parent / f"{args.checkpoint.stem}_evaluation"
    output_dir = args.output_dir or default_dir
    output_csv = output_dir / "test_metrics.csv"
    output_html = output_dir / "test_results.html"
    torch.set_num_threads(4)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    test_ids = saved.get("test_ids")
    if not test_ids:
        raise ValueError("模型权重未记录 test_ids，无法还原对应测试集。")
    grid = tuple(args.grid) if args.grid else (saved["size"], saved["size"])
    dx, dy = (None, None) if args.grid else saved["spacing"]
    cases = read_cases(args.archive, grid, dx=dx, dy=dy, case_ids=set(test_ids))
    by_id = {case[0]: case for case in cases}
    missing = [case_id for case_id in test_ids if case_id not in by_id]
    if missing:
        raise ValueError(f"数据包缺少权重记录的验证工况：{missing}")
    test = [by_id[case_id] for case_id in test_ids]

    model = TerminalPredictor(saved, DEVICE)
    baseline = None
    if args.baseline:
        reference = torch.load(args.baseline, map_location="cpu", weights_only=True)
        if (reference["size"] != saved["size"] or tuple(reference["spacing"]) != tuple(saved["spacing"])
                or set(reference.get("test_ids", ())) != set(test_ids)):
            raise ValueError("对比权重必须记录相同的测试工况和物理网格。")
        baseline = TerminalPredictor(reference, DEVICE)
    transform = Db4Transform2D().to(DEVICE)

    # Warm up the runtime separately so first-use overhead does not pollute a case time.
    first_fields, first_parameters = test[0][1], test[0][2]
    with torch.inference_mode():
        warm_shape = first_fields[0].to(DEVICE)[None]
        warm_parameters = first_parameters.to(DEVICE)[None]
        _ = model.predict_tensor(warm_shape, warm_parameters, grid_spacing=test[0][3])
    synchronize(DEVICE)

    rows = []
    with torch.inference_mode():
        for case_id, fields, parameters, spacing in test:
            shape = fields[0].to(DEVICE)[None]
            parameters = parameters.to(DEVICE)[None]
            synchronize(DEVICE)
            start = time.perf_counter()
            predicted = model.predict_tensor(shape, parameters, grid_spacing=spacing)[0]
            synchronize(DEVICE)
            elapsed = time.perf_counter() - start

            target_tensor = fields[1:].to(DEVICE)
            metrics = relative_l2_columns(predicted, target_tensor, transform)
            if baseline is not None:
                baseline_prediction = baseline.predict_tensor(shape, parameters, grid_spacing=spacing)[0]
                baseline_metrics = relative_l2_columns(baseline_prediction, target_tensor, transform)
                metrics.update({f"baseline_{key}": value for key, value in baseline_metrics.items()})
                metrics.update({f"delta_{key}": metrics[key] - value for key, value in baseline_metrics.items()})
            prediction = predicted.cpu().numpy()
            target = fields[1:].numpy()
            mse = []
            mae = []
            for predicted_field, target_field in zip(prediction, target):
                mse.append(float(np.square(predicted_field - target_field).mean()))
                mae.append(float(np.abs(predicted_field - target_field).mean()))
            row = {
                "case_id": case_id,
                **metrics,
                "pressure_mse": mse[0],
                "elastic_mse_um2": mse[1] * 1e6,
                "plastic_mse_um2": mse[2] * 1e6,
                "pressure_mae": mae[0],
                "elastic_mae_um": mae[1] * 1000.,
                "plastic_mae_um": mae[2] * 1000.,
                "prediction_seconds": elapsed,
            }
            rows.append(row)
            if not args.no_plots:
                save_case_plot(case_id, prediction, target, row, output_dir / "test_plots")

    output_dir.mkdir(parents=True, exist_ok=True)
    columns = tuple(rows[0])
    with output_csv.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    if not args.no_plots:
        write_html(rows, output_html)

    values = np.asarray([[row[column] for column in columns[1:4]] for row in rows])
    times = np.asarray([row["prediction_seconds"] for row in rows])
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Green kernel: {model.model.green_kernel}")
    print(f"Device: {DEVICE} | test cases: {len(rows)}")
    print("case | pressure L2 | elastic L2 | plastic L2 | prediction time (s)")
    for row in rows:
        print(f"{row['case_id']:>4} | {row['pressure_relative_l2']:.6%} | "
              f"{row['elastic_relative_l2']:.6%} | {row['plastic_relative_l2']:.6%} | "
              f"{row['prediction_seconds']:.6f}")
    print(f"Mean L2: pressure={values[:, 0].mean():.6%}, "
          f"elastic={values[:, 1].mean():.6%}, plastic={values[:, 2].mean():.6%}")
    print(f"Mean prediction time: {times.mean():.6f} s/case")
    if baseline is not None:
        print(f"Baseline Green kernel: {baseline.model.green_kernel}")
        baseline_means = [np.mean([row[f"baseline_{column}"] for row in rows]) for column in columns[1:4]]
        print("Baseline mean L2 (p, ue, up): " + ", ".join(f"{value:.6%}" for value in baseline_means))
    print(f"CSV saved to: {output_csv}")
    if not args.no_plots:
        print(f"HTML saved to: {output_html}")


if __name__ == "__main__":
    main()
