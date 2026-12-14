"""File and command-line inference for saved terminal-contact checkpoints."""

import argparse
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat
import torch
from train_terminal import infer_terminal_fields, metadata_grid_geometry


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "runs" / "terminal" / "operator.pt"
OUTPUT = ROOT / "runs" / "terminal" / "prediction.npz"
FIELDS = ("pressure", "elastic", "plastic")
GRID_KEYS = ("dx", "dy", "x", "y")


def effective_modulus(parameters):
    return 1 / sum(
        (1 - parameters[f"n{i}"] ** 2) / parameters[f"E{i}"] for i in (1, 2)
    )


def equivalent_parameters(raw):
    """Validate inference inputs and produce the model's five scaled features."""
    required = ("F", "E1", "E2", "n1", "n2", "Q1", "T1")
    if not all(key in raw for key in required):
        raise ValueError(f"Prediction parameters must include {required}.")
    values = {key: float(raw[key]) for key in required}
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError("Load and material parameters must be finite.")
    if values["F"] <= 0 or values["E1"] <= 0 or values["E2"] <= 0 or values["Q1"] <= 0:
        raise ValueError("Load, Young's moduli and yield strength must be positive.")
    if not (-1 < values["n1"] < 0.5 and -1 < values["n2"] < 0.5):
        raise ValueError("Both Poisson ratios must be between -1 and 0.5.")
    if not (0 <= values["T1"] < values["E1"]):
        raise ValueError("The soft-material tangent modulus must satisfy 0 <= T1 < E1.")
    return np.array(
        [values["F"], effective_modulus(values), values["n1"], values["Q1"], values["T1"]],
        dtype=np.float32,
    )


def predict_fields(checkpoint, shape, raw_parameters, device, *, grid_spacing=None, coarse_to_fine=None):
    """Load one checkpoint and return pressure plus elastic/plastic displacement fields."""
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    shape = np.asarray(shape, dtype=np.float32)
    parameters = equivalent_parameters(raw_parameters)
    if shape.ndim != 2 or not np.isfinite(shape).all():
        raise ValueError("形貌必须是有限的二维数组。")
    output = infer_terminal_fields(saved, shape, parameters, device, grid_spacing=grid_spacing,
                                   coarse_to_fine=coarse_to_fine)
    return dict(zip(FIELDS, output))


def predict_surface(shape, *, F, E1, E2, n1, n2, Q1, T1,
                    checkpoint=CHECKPOINT, device=None, grid_spacing=None, coarse_to_fine=None):
    """Return pressure in MPa and elastic/plastic displacements in mm."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    parameters = dict(F=F, E1=E1, E2=E2, n1=n1, n2=n2, Q1=Q1, T1=T1)
    return predict_fields(checkpoint, shape, parameters, device, grid_spacing=grid_spacing,
                          coarse_to_fine=coarse_to_fine)


def mat_variables(path, keys):
    """Read MAT v5/v7.3 arrays with MATLAB's row/column orientation."""
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as mat_file:
            result = {key: np.asarray(mat_file[key]).T.copy() for key in keys
                      if isinstance(mat_file.get(key), h5py.Dataset)}
            grid = mat_file.get("grid") if "grid" in keys else None
            if isinstance(grid, h5py.Group):
                nested = {}
                for key in GRID_KEYS:
                    dataset = grid.get(key)
                    if not isinstance(dataset, h5py.Dataset):
                        continue
                    if h5py.check_dtype(ref=dataset.dtype) is not None:
                        if dataset.size != 1:
                            raise ValueError("MATLAB grid 需要是标量结构体。")
                        dataset = mat_file[np.asarray(dataset).item()]
                    nested[key] = np.asarray(dataset).T.copy()
                result["grid"] = nested
            return result
    return loadmat(path, variable_names=keys, simplify_cells="grid" in keys)


def geometry_metadata(variables):
    nested = variables.get("grid")
    metadata = {key: nested[key] for key in GRID_KEYS if key in nested} if isinstance(nested, dict) else {}
    metadata.update({key: variables[key] for key in GRID_KEYS if key in variables})
    return metadata


def mat_array(path, key):
    content = mat_variables(path, [key])
    if key not in content:
        raise KeyError(f"MAT file {path} has no variable {key!r}.")
    return np.asarray(content[key])


def _read_surface(surface, mat_key, *, include_grid):
    surface = Path(surface)
    suffix = surface.suffix.lower()
    metadata = {}
    if suffix == ".mat":
        if include_grid:
            variables = mat_variables(surface, [mat_key, *GRID_KEYS, "grid"])
            if mat_key not in variables:
                raise KeyError(f"MAT file {surface} has no variable {mat_key!r}.")
            result = variables[mat_key]
            metadata = geometry_metadata(variables)
        else:
            result = mat_array(surface, mat_key)
    elif suffix == ".npz":
        with np.load(surface, allow_pickle=False) as archive:
            result = archive[mat_key]
            if include_grid:
                metadata = {key: archive[key] for key in GRID_KEYS if key in archive}
    elif suffix == ".npy":
        result = np.load(surface, allow_pickle=False)
    else:
        raise ValueError("Shape file must be .npy, .npz or .mat.")
    result = np.asarray(result, dtype=np.float32)
    if result.ndim != 2 or min(result.shape) < 2 or not np.isfinite(result).all():
        raise ValueError("Shape must be a finite, nonempty two-dimensional array.")
    return result, metadata


def read_surface(surface, mat_key, *, return_spacing=False):
    result, metadata = _read_surface(surface, mat_key, include_grid=return_spacing)
    return (result, metadata_grid_geometry(metadata, result.shape)[0]) if return_spacing else result


def read_surface_geometry(surface, mat_key):
    field, metadata = _read_surface(surface, mat_key, include_grid=True)
    spacing, axes = metadata_grid_geometry(metadata, field.shape)
    return field, spacing, axes


def read_grid_geometry(path, shape):
    """Read a MATLAB grid file with top-level fields or a scalar grid struct."""
    variables = mat_variables(path, [*GRID_KEYS, "grid"])
    return metadata_grid_geometry(geometry_metadata(variables), shape)


def resolve_grid_spacing(*candidates):
    """Reconcile optional file spacing and explicit user spacing."""
    known = [tuple(spacing) for spacing in candidates if spacing is not None]
    if not known:
        return None
    if any(not np.allclose(known[0], spacing, rtol=1e-4, atol=0) for spacing in known[1:]):
        raise ValueError("文件中的网格间距与另一个形貌文件或手动指定的间距不一致。")
    return known[0]


def save_fields(fields, output):
    output = Path(output)
    if output.suffix.lower() != ".npz":
        output = output.with_suffix(".npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as file:
        np.savez_compressed(file, **fields)
    print(f"Prediction saved to {output.resolve()}", flush=True)
    return output


def predict_file(surface, *, mat_key="h_equivalent", output=OUTPUT, grid_spacing=None, **parameters):
    shape, detected = read_surface(surface, mat_key, return_spacing=True)
    spacing = resolve_grid_spacing(grid_spacing, detected)
    if grid_spacing is None and detected is not None:
        print(f"Grid spacing from input file: dx={spacing[0]:.8g} mm, dy={spacing[1]:.8g} mm", flush=True)
    return save_fields(predict_surface(shape, grid_spacing=spacing, **parameters), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surface", type=Path, help="Initial equivalent gap in mm (.npy, .npz or .mat).")
    parser.add_argument("--mat-key", default="h_equivalent", help="Surface variable name in a MAT or NPZ file.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device")
    for name, description in (
        ("F", "normal load in N"),
        ("E1", "soft material Young's modulus in MPa"),
        ("E2", "second material Young's modulus in MPa"),
        ("n1", "soft material Poisson ratio"),
        ("n2", "second material Poisson ratio"),
        ("Q1", "soft material yield strength in MPa"),
        ("T1", "soft material tangent modulus in MPa"),
    ):
        parser.add_argument(f"--{name}", type=float, required=True, help=description)
    parser.add_argument("--coarse-to-fine", action=argparse.BooleanOptionalAction,
                        help="Override automatic resampling when the input and checkpoint grids differ.")
    parser.add_argument("--grid-spacing", nargs=2, type=float, metavar=("DX", "DY"),
                        help="Input cell spacing in mm, given as dx dy.")
    args = parser.parse_args()
    if args.surface.suffix.lower() not in (".npy", ".npz", ".mat"):
        parser.error("surface must be .npy, .npz or .mat.")
    predict_file(
        args.surface, mat_key=args.mat_key, output=args.output,
        F=args.F, E1=args.E1, E2=args.E2, n1=args.n1, n2=args.n2, Q1=args.Q1, T1=args.T1,
        checkpoint=args.checkpoint, device=args.device, grid_spacing=args.grid_spacing,
        coarse_to_fine=args.coarse_to_fine,
    )


if __name__ == "__main__":
    main()
