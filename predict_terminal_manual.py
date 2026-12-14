"""独立预测入口：无命令行参数时逐项交互输入；--mode config 使用文件顶部配置。"""

import argparse
import json
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import torch
from predict_terminal import (OUTPUT, predict_surface, read_grid_geometry, read_surface,
                              read_surface_geometry, resolve_grid_spacing)
from predict_terminal import predict_fields as predict_fields
from train_terminal import prediction_spacing

# 填入三份原始文件的路径。形貌和网格间距的单位为 mm。
SURFACE_1 = "D:/documents/dpinn3/matlab/fixed_surfaces_300/h1.mat"  # 软材料形貌，例如 r"D:\documents\contact\h1.mat"
SURFACE_2 = "D:/documents/dpinn3/matlab/fixed_surfaces_300/h2.mat"  # 另一侧材料形貌，例如 r"D:\documents\contact\h2.mat"
SURFACE_1_KEY, SURFACE_2_KEY = "h1", "h2"

# 以下为示例工况。材料 1 是软材料，载荷单位 N，模量与屈服强度单位 MPa。
F = 815.0
E1, E2 = 129047.0, 200100.0
n1, n2 = 0.342, 0.293
Q1, T1 = 80.0, 2324.0

# 选择要使用的训练权重。可直接填写任意 .pt 权重文件路径；留空时运行后弹窗选择。
MODEL_PATH = "runs/terminal/operator.pt"
RESULT_PATH = OUTPUT.with_suffix(".png")
COARSE_TO_FINE = None  # Auto-select from the input grid. True/False overrides it.
GRID_SPACING = None  # (dx, dy) in mm, e.g. (0.001, 0.001) for a measured fine grid.
GRID_1_PATH, GRID_2_PATH = None, None  # Defaults to grid.mat next to each surface.
REQUIRE_COORDINATE_ALIGNMENT = False

# 可选。默认不加载 MATLAB 参考解；需要对比时再输入对应工况目录。
MATLAB_REFERENCE_DIR = ""
PLOT_FIELDS = (
    ("pressure", "Pressure", "MPa", 1, "pressure_distribution.mat", "P"),
    ("elastic", "Elastic displacement", "µm", 1000,
     "equivalent_elastic_displacement.mat", "u_elastic_equivalent"),
    ("plastic", "Plastic displacement", "µm", 1000,
     "equivalent_plastic_displacement.mat", "u_plastic_equivalent"),
)


def check_coordinate_alignment(first, second, spacing):
    """Check absolute sample locations in their stored row/column order."""
    for name, a, b, step in zip(("x", "y"), first, second, spacing):
        precision = max(np.finfo(axis.dtype).eps if np.issubdtype(axis.dtype, np.floating)
                        else np.finfo(np.float64).eps for axis in (a, b))
        magnitude = max(np.abs(a).max(), np.abs(b).max())
        tolerance = min(step * .01, max(step * 1e-4, 2 * precision * magnitude))
        difference = np.abs(a.astype(np.float64) - b.astype(np.float64))
        index = int(difference.argmax())
        if difference[index] > tolerance:
            raise ValueError(
                f"两侧 {name} 坐标未对齐，第 {index + 1} 个采样点相差 "
                f"{difference[index]:.8g} mm。请先统一坐标原点、方向和采样位置。"
            )


def read_aligned_gap(first_path, first_key, second_path, second_key, *,
                     grid_1=None, grid_2=None, grid_spacing=None, require_alignment=False):
    inputs = []
    for path, key, grid_file in ((first_path, first_key, grid_1),
                                 (second_path, second_key, grid_2)):
        field, spacing, axes = read_surface_geometry(path, key)
        if grid_file is None and axes is None:
            sibling = Path(path).with_name("grid.mat")
            grid_file = sibling if sibling.is_file() else None
        if grid_file is not None:
            side_spacing, side_axes = read_grid_geometry(grid_file, field.shape)
            spacing = resolve_grid_spacing(spacing, side_spacing)
            if axes is not None and side_axes is not None:
                check_coordinate_alignment(axes, side_axes, spacing)
            if axes is None:
                axes = side_axes
        inputs.append((field, spacing, axes, grid_file))

    (first, first_spacing, first_axes, first_grid), (second, second_spacing, second_axes, second_grid) = inputs
    if first.shape != second.shape:
        raise ValueError(f"两侧形貌尺寸不一致：{first.shape} 和 {second.shape}。")
    spacing = resolve_grid_spacing(grid_spacing, first_spacing, second_spacing)
    if first_axes is not None and second_axes is not None:
        check_coordinate_alignment(first_axes, second_axes, spacing)
        shared_grid = (first_grid is not None and second_grid is not None
                       and Path(first_grid).resolve() == Path(second_grid).resolve())
        print("坐标核对通过：两侧按共同 grid.mat 的坐标定义逐点对齐。"
              if shared_grid else "坐标核对通过：两侧的 x、y 坐标逐点一致。", flush=True)
    else:
        message = "两侧缺少完整的 x、y 坐标，无法确认坐标原点、方向和采样位置是否对齐。"
        if require_alignment:
            raise ValueError(message)
        print(f"{message} 本次按相同数组索引配对。", flush=True)
    gap = first.astype(float) - second.astype(float)
    gap -= gap.min()
    return gap, spacing


def read_reference(folder, input_shape, target_shape):
    folder = Path(folder)
    reference = {}
    for key, _, _, _, filename, variable in PLOT_FIELDS:
        field = read_surface(folder / filename, variable)
        if field.shape != input_shape or field.shape != target_shape or not np.isfinite(field).all():
            raise ValueError(f"MATLAB 参考场 {filename} 与输入或预测网格不一致，或包含无效值。")
        reference[key] = field
    return reference


def save_image(fields, width, height, reference=None, output=RESULT_PATH,
               prediction_seconds=None):
    path = Path(output).with_suffix(".png")
    path_3d = path.with_name(f"{path.stem}_3d{path.suffix}")
    path.parent.mkdir(parents=True, exist_ok=True)
    extent = (-width / 2, width / 2, -height / 2, height / 2)
    comparison = reference is not None
    rows = 3 if comparison else 1
    figsize = (14, 11) if comparison else (14, 4.6)
    fig, axes = plt.subplots(rows, 3, squeeze=False, figsize=figsize, layout="constrained")
    fig_3d, axes_3d = plt.subplots(
        rows, 3, squeeze=False, figsize=figsize, layout="constrained",
        subplot_kw={"projection": "3d"},
    )
    if prediction_seconds is not None:
        timing_title = f"Prediction time: {prediction_seconds:.4f} s"
        fig.suptitle(timing_title)
        fig_3d.suptitle(timing_title)
    try:
        for index, (key, title, unit, factor, _, _) in enumerate(PLOT_FIELDS):
            predicted = fields[key] * factor
            if comparison:
                matlab = reference[key] * factor
                difference = predicted - matlab
                mae = np.abs(difference).mean()
                reference_norm = np.linalg.norm(matlab)
                relative = f"{np.linalg.norm(difference) / reference_norm:.2%}" if reference_norm else "N/A"
                console_unit = unit.replace("µ", "u")
                print(f"{title} | MAE {mae:.4g} {console_unit} | Relative L2 {relative}", flush=True)
                low = min(predicted.min(), matlab.min())
                high = max(predicted.max(), matlab.max())
                limit = max(float(np.abs(difference).max()), np.finfo(float).eps)
                panels = (
                    (predicted, f"{title} | Model", "viridis", low, high),
                    (matlab, "MATLAB", "viridis", low, high),
                    (difference, f"Model − MATLAB | MAE {mae:.3g} {unit}\nRelative L2 {relative}",
                     "RdBu_r", -limit, limit),
                )
                row_axes = axes[index]
                row_axes_3d = axes_3d[index]
            else:
                panels = ((predicted, title, "viridis", None, None),)
                row_axes = axes[0, index:index + 1]
                row_axes_3d = axes_3d[0, index:index + 1]
            for ax, (field, heading, cmap, low, high) in zip(row_axes, panels):
                image = ax.imshow(field, origin="lower", extent=extent, interpolation="nearest",
                                  cmap=cmap, vmin=low, vmax=high)
                ax.set(title=heading, xlabel="x (mm)", ylabel="y (mm)")
                fig.colorbar(image, ax=ax, label=unit, shrink=0.84)
            for ax, (field, heading, cmap, low, high) in zip(row_axes_3d, panels):
                ny, nx = field.shape
                x = np.linspace(-width / 2, width / 2, nx)
                y = np.linspace(-height / 2, height / 2, ny)
                xx, yy = np.meshgrid(x, y)
                stride = max(1, int(np.ceil(max(nx, ny) / 128)))
                values = field[::stride, ::stride]
                plot_low, plot_high = low, high
                if plot_low is not None and plot_high is not None and plot_high <= plot_low:
                    plot_high = plot_low + np.finfo(float).eps
                surface = ax.plot_surface(
                    xx[::stride, ::stride], yy[::stride, ::stride], values,
                    cmap=cmap, vmin=plot_low, vmax=plot_high, rstride=1, cstride=1,
                    linewidth=0, antialiased=True,
                )
                ax.set(title=heading, xlabel="x (mm)", ylabel="y (mm)", zlabel=unit)
                ax.view_init(elev=32, azim=-135)
                ax.set_box_aspect((1, 1, 0.6))
                if plot_low is not None and plot_high is not None:
                    ax.set_zlim(plot_low, plot_high)
                fig_3d.colorbar(surface, ax=ax, label=unit, shrink=0.62, pad=0.12)
        fig.savefig(path, dpi=180)
        fig_3d.savefig(path_3d, dpi=180)
        timing_path = path.with_suffix(".json")
        timing_path.write_text(
            json.dumps(
                {
                    "prediction_seconds": prediction_seconds,
                    "timing_scope": (
                        "predict_surface call, including checkpoint loading, model setup, "
                        "Green-kernel construction, and one forward pass"
                    ),
                    "image_2d": str(path.resolve()),
                    "image_3d": str(path_3d.resolve()),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        plt.show(block=True)
    finally:
        plt.close(fig)
        plt.close(fig_3d)
    print(f"Prediction image saved to {path.resolve()}", flush=True)
    print(f"3D surface image saved to {path_3d.resolve()}", flush=True)
    if prediction_seconds is not None:
        print(f"Prediction time: {prediction_seconds:.4f} s", flush=True)
        print(f"Timing summary saved to {path.with_suffix('.json').resolve()}", flush=True)


def prompt_path(label, default=None, *, optional=False):
    default_text = f" [{default}]" if default else ""
    while True:
        entered = input(f"{label}{default_text}：").strip()
        if not entered:
            if default:
                return Path(default)
            if optional:
                return None
            print("此路径不能为空。")
            continue
        if entered.lower() in ("none", "无", "跳过"):
            if optional:
                return None
            print("此路径不能为空。")
            continue
        return Path(entered.strip("\"'"))


def prompt_mat_path(label):
    while True:
        path = prompt_path(label)
        if path.suffix.lower() == ".mat":
            return path
        print("形貌文件必须是 .mat 文件。")


def prompt_float(label, default=None, *, optional=False):
    default_text = f" [{default}]" if default is not None else ""
    while True:
        entered = input(f"{label}{default_text}：").strip()
        if not entered:
            if default is not None:
                return float(default)
            if optional:
                return None
            print("请输入数值。")
            continue
        if entered.lower() in ("none", "无", "跳过"):
            if optional:
                return None
            print("此项不能为空。")
            continue
        try:
            value = float(entered)
        except ValueError:
            print("请输入有效数字。")
            continue
        if not np.isfinite(value):
            print("数值必须是有限值。")
            continue
        return value


def interactive_settings():
    print("接触预测交互输入（形貌需输入 .mat 路径；其他项目可回车使用默认值；可选路径输入 none 跳过）。")
    surface_1 = prompt_mat_path("请输入材料 1 的 .mat 形貌文件路径")
    surface_2 = prompt_mat_path("请输入材料 2 的 .mat 形貌文件路径")
    return {
        "surface_1": surface_1,
        "surface_2": surface_2,
        "surface_1_key": SURFACE_1_KEY,
        "surface_2_key": SURFACE_2_KEY,
        "F": prompt_float("载荷 F（N）", F),
        "E1": prompt_float("材料 1 杨氏模量 E1（MPa）", E1),
        "E2": prompt_float("材料 2 杨氏模量 E2（MPa）", E2),
        "n1": prompt_float("材料 1 泊松比 n1", n1),
        "n2": prompt_float("材料 2 泊松比 n2", n2),
        "Q1": prompt_float("软材料屈服强度 Q1（MPa）", Q1),
        "T1": prompt_float("软材料切线模量 T1（MPa）", T1),
        "model": prompt_path("训练权重文件", MODEL_PATH, optional=True),
        "reference": prompt_path("MATLAB 参考结果目录（可选，回车或输入 none 跳过）",
                                 MATLAB_REFERENCE_DIR,
                                 optional=True),
        "output": prompt_path("预测图片保存路径", RESULT_PATH),
        "grid_1": GRID_1_PATH,
        "grid_2": GRID_2_PATH,
        "require_alignment": REQUIRE_COORDINATE_ALIGNMENT,
    }


def parse_settings(argv=None):
    parser = argparse.ArgumentParser(
        description="预测接触压力、弹性位移和塑性位移。无命令行参数时逐项提示输入。"
    )
    parser.add_argument("--mode", choices=("config", "cli", "interactive"),
                        help="config 使用文件顶部配置；cli 使用命令行参数；interactive 逐项提示。")
    parser.add_argument("--surface-1", type=Path, help="材料 1 形貌文件（.mat 或 .npy）。")
    parser.add_argument("--surface-2", type=Path, help="材料 2 形貌文件（.mat 或 .npy）。")
    parser.add_argument("--surface-1-key", default=SURFACE_1_KEY)
    parser.add_argument("--surface-2-key", default=SURFACE_2_KEY)
    parser.add_argument("--F", type=float, help="法向载荷，N。")
    parser.add_argument("--E1", type=float, help="材料 1 杨氏模量，MPa。")
    parser.add_argument("--E2", type=float, help="材料 2 杨氏模量，MPa。")
    parser.add_argument("--n1", type=float, help="材料 1 泊松比。")
    parser.add_argument("--n2", type=float, help="材料 2 泊松比。")
    parser.add_argument("--Q1", type=float, help="软材料屈服强度，MPa。")
    parser.add_argument("--T1", type=float, help="软材料切线模量，MPa。")
    parser.add_argument("--model", type=Path, help="训练权重 .pt/.pth。")
    parser.add_argument("--reference", type=Path, help="可选 MATLAB 工况结果目录。")
    parser.add_argument("--output", type=Path, help="输出 PNG 路径。")
    parser.add_argument("--coarse-to-fine", action=argparse.BooleanOptionalAction,
                        help="Override automatic resampling when the input and checkpoint grids differ.")
    parser.add_argument("--grid-spacing", nargs=2, type=float, metavar=("DX", "DY"),
                        help="Input cell spacing in mm, given as dx dy.")
    parser.add_argument("--grid-1", type=Path, help="材料 1 的网格 MAT 文件，默认查找同目录的 grid.mat。")
    parser.add_argument("--grid-2", type=Path, help="材料 2 的网格 MAT 文件，默认查找同目录的 grid.mat。")
    parser.add_argument("--require-coordinate-alignment", action="store_true",
                        help="缺少完整坐标、无法确认两侧对齐时停止预测。")
    args = parser.parse_args(argv)

    raw_args = sys.argv[1:] if argv is None else argv
    supplied_inputs = []
    skip_mode_value = False
    for arg in raw_args:
        if skip_mode_value:
            skip_mode_value = False
            continue
        if arg == "--mode":
            skip_mode_value = True
            continue
        if not arg.startswith("--mode="):
            supplied_inputs.append(arg)
    mode = args.mode or ("cli" if supplied_inputs else "interactive")
    if mode == "interactive":
        if supplied_inputs:
            parser.error("交互模式不接受其他命令行参数；请移除参数或选择 --mode cli。")
        return interactive_settings()
    if mode == "config":
        if supplied_inputs:
            parser.error("使用命令行参数时请选择 --mode cli，或移除 --mode config。")
        return {
            "surface_1": Path(SURFACE_1) if SURFACE_1 else None,
            "surface_2": Path(SURFACE_2) if SURFACE_2 else None,
            "surface_1_key": SURFACE_1_KEY,
            "surface_2_key": SURFACE_2_KEY,
            "F": F,
            "E1": E1,
            "E2": E2,
            "n1": n1,
            "n2": n2,
            "Q1": Q1,
            "T1": T1,
            "model": Path(MODEL_PATH) if MODEL_PATH else None,
            "reference": Path(MATLAB_REFERENCE_DIR) if MATLAB_REFERENCE_DIR else None,
            "output": Path(RESULT_PATH),
            "coarse_to_fine": COARSE_TO_FINE,
            "grid_spacing": GRID_SPACING,
            "grid_1": GRID_1_PATH,
            "grid_2": GRID_2_PATH,
            "require_alignment": REQUIRE_COORDINATE_ALIGNMENT,
        }

    required = ("surface_1", "surface_2", "F", "E1", "E2", "n1", "n2", "Q1", "T1")
    missing = [name for name in required if getattr(args, name) is None]
    if missing:
        parser.error(f"--mode cli 缺少必填参数：{', '.join('--' + name.replace('_', '-') for name in missing)}")
    return {
        "surface_1": args.surface_1,
        "surface_2": args.surface_2,
        "surface_1_key": args.surface_1_key,
        "surface_2_key": args.surface_2_key,
        "F": args.F,
        "E1": args.E1,
        "E2": args.E2,
        "n1": args.n1,
        "n2": args.n2,
        "Q1": args.Q1,
        "T1": args.T1,
        "model": args.model if args.model is not None else (Path(MODEL_PATH) if MODEL_PATH else None),
        "reference": args.reference,
        "coarse_to_fine": args.coarse_to_fine,
        "grid_spacing": args.grid_spacing,
        "grid_1": args.grid_1,
        "grid_2": args.grid_2,
        "require_alignment": args.require_coordinate_alignment,
        "output": args.output if args.output is not None else Path(RESULT_PATH),
    }


def main(argv=None):
    settings = parse_settings(argv)
    model_path = settings["model"]
    if model_path is None:
        from tkinter import Tk, filedialog
        root = Tk()
        root.withdraw()
        selected = filedialog.askopenfilename(
            title="选择训练模型权重",
            initialdir=str(Path(__file__).resolve().parent / "runs"),
            filetypes=(("PyTorch weights", "*.pt *.pth"), ("All files", "*.*")),
        )
        root.destroy()
        if not selected:
            raise SystemExit("未选择模型权重，已取消预测。")
        model_path = Path(selected)
    if not model_path.is_file():
        raise FileNotFoundError(f"找不到模型权重：{model_path.resolve()}")
    if settings["surface_1"] is None or settings["surface_2"] is None:
        raise SystemExit("请在文件顶部填写两侧形貌路径，或使用 --mode cli 输入路径。")
    gap, measured_spacing = read_aligned_gap(
        settings["surface_1"], settings["surface_1_key"], settings["surface_2"], settings["surface_2_key"],
        grid_1=settings["grid_1"], grid_2=settings["grid_2"], grid_spacing=settings.get("grid_spacing"),
        require_alignment=settings["require_alignment"],
    )
    checkpoint_data = torch.load(model_path, map_location="cpu", weights_only=True)
    coarse_to_fine = settings.get("coarse_to_fine")
    spacing = prediction_spacing(checkpoint_data, gap.shape, measured_spacing,
                                 coarse_to_fine=coarse_to_fine)
    print(f"Grid {gap.shape[1]} × {gap.shape[0]} | dx={spacing[0]:.8g} mm "
          f"dy={spacing[1]:.8g} mm | domain "
          f"{gap.shape[1] * spacing[0]:.8g} × {gap.shape[0] * spacing[1]:.8g} mm", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    prediction_started = time.perf_counter()
    fields = predict_surface(
        gap, checkpoint=model_path,
        F=settings["F"], E1=settings["E1"], E2=settings["E2"],
        n1=settings["n1"], n2=settings["n2"], Q1=settings["Q1"], T1=settings["T1"],
        device=device, grid_spacing=spacing, coarse_to_fine=coarse_to_fine,
    )
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    prediction_seconds = time.perf_counter() - prediction_started
    reference = None
    if settings["reference"]:
        reference = read_reference(settings["reference"], gap.shape, fields["pressure"].shape)
    save_image(fields, gap.shape[1] * spacing[0], gap.shape[0] * spacing[1],
               reference, output=settings["output"],
               prediction_seconds=prediction_seconds)


if __name__ == "__main__":
    main()
