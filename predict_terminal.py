"""Standalone inference for saved terminal-contact checkpoints.

This module intentionally contains the inference-time model definition. It does
not import the training program or the legacy physics.py module.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat
import torch
from train_terminal import infer_terminal_fields


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "runs" / "terminal" / "operator.pt"
OUTPUT = ROOT / "runs" / "terminal" / "prediction.npz"
FIELDS = ("pressure", "elastic", "plastic")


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


def mat_array(path, key):
    """Read MAT v5/v7.3 arrays and preserve MATLAB's row/column orientation."""
    path = Path(path)
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as mat_file:
            if key not in mat_file:
                raise KeyError(f"MAT file {path} has no variable {key!r}.")
            return np.asarray(mat_file[key]).T.copy()
    content = loadmat(path, variable_names=[key])
    if key not in content:
        raise KeyError(f"MAT file {path} has no variable {key!r}.")
    return np.asarray(content[key])


def read_surface(surface, mat_key):
    surface = Path(surface)
    suffix = surface.suffix.lower()
    if suffix == ".mat":
        result = mat_array(surface, mat_key)
    elif suffix == ".npy":
        result = np.load(surface, allow_pickle=False)
    else:
        raise ValueError("Shape file must be .npy or .mat.")
    result = np.asarray(result, dtype=np.float32)
    if result.ndim != 2 or min(result.shape) < 2 or not np.isfinite(result).all():
        raise ValueError("Shape must be a finite, nonempty two-dimensional array.")
    return result


def save_fields(fields, output):
    output = Path(output)
    if output.suffix.lower() != ".npz":
        output = output.with_suffix(".npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as file:
        np.savez_compressed(file, **fields)
    print(f"Prediction saved to {output.resolve()}", flush=True)
    return output


def predict_file(surface, *, mat_key="h_equivalent", output=OUTPUT, **parameters):
    shape = read_surface(surface, mat_key)
    return save_fields(predict_surface(shape, **parameters), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surface", type=Path, help="Initial equivalent gap in mm (.npy or .mat).")
    parser.add_argument("--mat-key", default="h_equivalent", help="Variable name for a MAT surface.")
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
                        help="Override automatic tiling when both input axes exceed the checkpoint grid.")
    parser.add_argument("--grid-spacing", nargs=2, type=float, metavar=("DX", "DY"),
                        help="Input cell spacing in mm, given as dx dy.")
    args = parser.parse_args()
    if args.surface.suffix.lower() not in (".npy", ".mat"):
        parser.error("surface must be .npy or .mat.")
    predict_file(
        args.surface, mat_key=args.mat_key, output=args.output,
        F=args.F, E1=args.E1, E2=args.E2, n1=args.n1, n2=args.n2, Q1=args.Q1, T1=args.T1,
        checkpoint=args.checkpoint, device=args.device, grid_spacing=args.grid_spacing,
        coarse_to_fine=args.coarse_to_fine,
    )


if __name__ == "__main__":
    main()
