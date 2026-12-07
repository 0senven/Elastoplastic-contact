"""Supervised terminal-field prediction on the random-surface MATLAB data."""

import argparse
from io import BytesIO
from pathlib import Path
import time
from zipfile import ZipFile

import h5py
import numpy as np
from scipy.fft import rfft2
from scipy.io import loadmat
import torch
from torch import nn
from torch.nn import functional as F
from wavelet_operator import WaveletIntegral2D

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data" / "random surface300" / "run_002.zip"
FIELDS = ("pressure", "elastic", "plastic")
DX = None  # 默认从 MATLAB 存档读取；需要时可手动指定，且必须与标签一致。
DY = None  # 默认从 MATLAB 存档读取；需要时可手动指定，且必须与标签一致。
RAW_INPUT_KEYS = ("F", "E1", "E2", "n1", "n2", "Q1", "T1")
OPERATOR_LAYOUTS = {
    "fourier": ("fourier", "fourier", "fourier"),
    "wavelet": ("wavelet", "pointwise", "wavelet"),
    "hybrid": ("wavelet", "fourier", "wavelet"),
}
GREEN_KERNELS = ("matlab", "mirror")

CELL_CORNERS = ((1, 1, 1), (1, -1, -1), (-1, -1, 1), (-1, 1, -1))


def displacement_kernel(shape, dx, dy, *, convention="mirror"):
    """单位等效模量下，镜像周期网格的矩形压力单元法向位移核。"""
    if len(shape) != 2 or any(not isinstance(n, (int, np.integer)) or n < 1 for n in shape):
        raise ValueError("Green kernel shape must contain two positive integers.")
    if not np.isfinite((dx, dy)).all() or dx <= 0 or dy <= 0:
        raise ValueError("Green kernel spacing must be finite and positive.")
    if convention not in GREEN_KERNELS:
        raise ValueError(f"Unsupported Green kernel convention: {convention}")
    ny, nx = shape
    y, x = np.arange(ny + 1) * dy, np.arange(nx + 1) * dx
    xx, yy = np.meshgrid(x, y)
    influence = np.zeros_like(xx)
    for a, b, sign in CELL_CORNERS:
        xc, yc = xx + a * dx / 2, yy + b * dy / 2
        r = np.hypot(xc, yc)
        # log(r + x) loses precision when x is negative and |y| is small.
        # Use (r + x)(r - x) = y² on that side of the axis.
        log_r_plus_x = np.empty_like(r)
        positive_x = xc >= 0
        log_r_plus_x[positive_x] = np.log(r[positive_x] + xc[positive_x])
        log_r_plus_x[~positive_x] = (2 * np.log(np.abs(yc[~positive_x]))
                                     - np.log(r[~positive_x] - xc[~positive_x]))
        log_r_plus_y = np.empty_like(r)
        positive_y = yc >= 0
        log_r_plus_y[positive_y] = np.log(r[positive_y] + yc[positive_y])
        log_r_plus_y[~positive_y] = (2 * np.log(np.abs(xc[~positive_y]))
                                     - np.log(r[~positive_y] - yc[~positive_y]))
        influence += sign * (yc * log_r_plus_x + xc * log_r_plus_y)
    # In each 2N cycle, +N and -N are the same bin. Include it once.
    y_index = np.arange(2 * ny)
    x_index = np.arange(2 * nx)
    y_index = np.minimum(y_index, 2 * ny - y_index)
    x_index = np.minimum(x_index, 2 * nx - x_index)
    kernel = influence[np.ix_(y_index, x_index)] / np.pi
    if convention == "matlab":
        # Reproduce the bundled MATLAB labels and historical checkpoints.
        kernel[ny, :] = 0
        kernel[:, nx] = 0
    return rfft2(kernel)


def effective_modulus(row):
    return 1 / sum((1 - row[f"n{i}"] ** 2) / row[f"E{i}"] for i in (1, 2))


def validate_j2_parameters(young_modulus, poisson_ratio, initial_yield, tangent_modulus):
    """Apply the same finite and physical-domain checks to every J2 entry point."""
    values = tuple(value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
                   for value in (young_modulus, poisson_ratio, initial_yield, tangent_modulus))
    young_modulus, poisson_ratio, initial_yield, tangent_modulus = values
    if not all(np.isfinite(value).all() for value in values):
        raise ValueError("J2 parameters E, nu, yield and tangent modulus must be finite.")
    valid = (np.all(young_modulus > 0) and np.all((poisson_ratio > -1) & (poisson_ratio < 0.5))
             and np.all(initial_yield > 0)
             and np.all((tangent_modulus >= 0) & (tangent_modulus < young_modulus)))
    if not valid:
        raise ValueError("J2 requires E > 0, -1 < nu < 0.5, yield > 0 and 0 <= tangent modulus < E.")


def j2_radial_return(strain_increment, stress, plastic_strain, equivalent_plastic_strain,
                     young_modulus, poisson_ratio, initial_yield, tangent_modulus):
    """Small-strain associative J2 with linear isotropic hardening.

    Tensor arguments have trailing (3, 3) axes and use tensor shear strains.
    State and material tensors must be broadcastable over the integration points.
    This function requires material Young's modulus, not contact equivalent modulus.
    """
    validate_j2_parameters(young_modulus, poisson_ratio, initial_yield, tangent_modulus)
    shear = young_modulus / (2 * (1 + poisson_ratio))
    bulk = young_modulus / (3 * (1 - 2 * poisson_ratio))
    hardening = young_modulus * tangent_modulus / (young_modulus - tangent_modulus)
    identity = torch.eye(3, dtype=stress.dtype, device=stress.device)
    trace_increment = strain_increment.diagonal(dim1=-2, dim2=-1).sum(-1)
    deviator_increment = strain_increment - trace_increment[..., None, None] * identity / 3
    trial = (stress + 2 * shear[..., None, None] * deviator_increment
             + bulk[..., None, None] * trace_increment[..., None, None] * identity)
    mean = trial.diagonal(dim1=-2, dim2=-1).sum(-1) / 3
    deviator = trial - mean[..., None, None] * identity
    # vector_norm has a finite zero derivative at a zero deviatoric stress.
    trial_equivalent = (1.5 ** 0.5) * torch.linalg.vector_norm(deviator.flatten(-2), dim=-1)
    yield_strength = initial_yield + hardening * equivalent_plastic_strain
    increment = (trial_equivalent - yield_strength).clamp_min(0) / (3 * shear + hardening)
    safe_equivalent = trial_equivalent.clamp_min(torch.finfo(stress.dtype).tiny)
    direction = 1.5 * deviator / safe_equivalent[..., None, None]
    plastic_increment = increment[..., None, None] * direction
    corrected = trial - 2 * shear[..., None, None] * plastic_increment
    return corrected, plastic_strain + plastic_increment, equivalent_plastic_strain + increment


class J2TrainingBranch(nn.Module):
    """Predict subsurface displacement on training-only collocation patches."""

    def __init__(self, depth_points):
        super().__init__()
        self.depth_points = depth_points
        self.network = nn.Sequential(nn.Conv2d(11, 16, 3, padding=1), nn.Tanh(),
                                     nn.Conv2d(16, 3 * depth_points - 1, 3, padding=1))
        nn.init.normal_(self.network[-1].weight, std=1e-3)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, shape, fields, material, fraction, depth):
        # material = E1, nu1, Q1, T1. Fraction zero gives the unloaded reference.
        batch, _, height, width = fields.shape
        scales = fields.new_tensor([1e5, 1., 1e3, 1e4])
        constants = (material / scales)[:, :, None, None].expand(-1, -1, height, width)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, height, device=fields.device),
                                torch.linspace(-1, 1, width, device=fields.device), indexing="ij")
        position = torch.stack((xx, yy))[None].expand(batch, -1, -1, -1)
        inputs = torch.cat((shape[:, None] / depth, fields / fields.new_tensor(
            [1000., depth, depth])[None, :, None, None], constants, position,
                            torch.full_like(shape[:, None], fraction)), dim=1)
        raw = self.network(inputs)
        ux = raw[:, :self.depth_points]
        uy = raw[:, self.depth_points:2 * self.depth_points]
        # u_z at z=0 is prescribed by the contact fields in j2_training_loss;
        # omit that redundant degree of freedom from the trainable output.
        uz = torch.cat((raw.new_zeros((batch, 1, height, width)),
                        raw[:, 2 * self.depth_points:]), dim=1)
        displacement = torch.stack((ux, uy, uz), dim=2)
        # The local window is a truncated half-space: displacement decays to
        # zero on its lateral faces and on the bottom plane.
        y_window = torch.sin(torch.pi * (torch.arange(height, dtype=fields.dtype,
                                                       device=fields.device) + 0.5) / height)
        x_window = torch.sin(torch.pi * (torch.arange(width, dtype=fields.dtype,
                                                       device=fields.device) + 0.5) / width)
        lateral_window = (y_window[:, None] * x_window[None, :])[None, None, :, :, None]
        depth_fraction = torch.linspace(0, 1, self.depth_points, dtype=fields.dtype,
                                        device=fields.device)[None, :, None, None, None]
        return (displacement.permute(0, 1, 3, 4, 2) * depth * fraction
                * (1 - depth_fraction) * lateral_window)


def displacement_strain(displacement, dx, dy, dz):
    # Tensor shape B, z, y, x, (u_x, u_y, u_z); all lengths are in mm.
    # torch.gradient follows tensor axes z,y,x, while grad(u) columns are x,y,z.
    du_dz, du_dy, du_dx = torch.gradient(displacement, spacing=(dz, dy, dx), dim=(1, 2, 3))
    grad_u = torch.stack((du_dx, du_dy, du_dz), dim=-1)
    return 0.5 * (grad_u + grad_u.transpose(-1, -2))


@torch.no_grad()
def pressure_patch_starts(pressure, core_width, width):
    """Select up to four well-separated cores by local mean contact pressure."""
    size = pressure.shape[-1]
    scores = F.avg_pool2d(pressure[None, None], core_width, stride=1)[0, 0]
    ys = torch.arange(scores.shape[0], device=scores.device)
    xs = torch.arange(scores.shape[1], device=scores.device)
    offset = (width - core_width) // 2
    starts = []
    for _ in range(4):
        value, index = scores.flatten().max(dim=0)
        if value.item() <= 0:
            break
        y, x = divmod(index.item(), scores.shape[1])
        start = (min(max(0, y - offset), size - width),
                 min(max(0, x - offset), size - width))
        starts.append(start)
        # Exclude overlapping cores and any core that maps to this same halo window.
        overlap = (ys[:, None] - y).abs().lt(core_width) & (xs[None, :] - x).abs().lt(core_width)
        duplicate = ((ys[:, None] - offset).clamp(0, size - width) == start[0]) & (
            (xs[None, :] - offset).clamp(0, size - width) == start[1])
        scores.masked_fill_(overlap | duplicate, 0)
    return starts


def j2_training_loss(model, branch, shape, parameters, material, steps, depth, patch_size,
                     *, terminal_pressure=None, sampling="pressure"):
    """Monotonic force loading with J2, equilibrium, and surface consistency."""
    from torch.utils.checkpoint import checkpoint

    if steps < 1:
        raise ValueError("J2 loading path requires at least one load step.")
    if (shape.ndim != 3 or shape.shape[-2] != shape.shape[-1]
            or shape.shape[0] != 1 or parameters.shape[0] != 1 or material.shape[0] != 1):
        raise ValueError("J2 collocation expects one sample with square surface grid and material tensors.")
    size = shape.shape[-1]
    if size < 3:
        raise ValueError("J2 collocation requires at least a 3-by-3 surface grid.")
    core_width = min(patch_size, size)
    # Use a same-size halo around each collocation region. The window tapers to
    # the half-space far-field approximation at its lateral faces.
    width = min(size, 3 * core_width)
    starts = []
    if sampling == "pressure":
        if terminal_pressure is None:
            with torch.no_grad():
                terminal_pressure = model(shape, parameters)[0, 0]
        starts = pressure_patch_starts(terminal_pressure, core_width, width)
    if not starts:
        axes = sorted(set(max(0, min(size - width, center - width // 2))
                          for center in (size // 4, 3 * size // 4)))
        starts = [(y, x) for y in axes for x in axes]
    patches = [(slice(y, y + width), slice(x, x + width)) for y, x in starts]
    local_shape = torch.cat([shape[:, y, x] for y, x in patches])
    local_material = material.expand(len(patches), -1)
    dz = depth / (branch.depth_points - 1)
    strain = shape.new_zeros((len(patches), branch.depth_points, width, width, 3, 3))
    stress, plastic = torch.zeros_like(strain), torch.zeros_like(strain)
    alpha = torch.zeros_like(strain[..., 0, 0])
    e, nu, q, tangent = (local_material[:, i, None, None, None] for i in range(4))
    pressure_scale = parameters[:, 3].clamp_min(1.)  # initial yield strength, MPa
    axis = torch.arange(width, dtype=shape.dtype, device=shape.device)
    window_axis = torch.sin(torch.pi * (axis + 0.5) / width)
    lateral_window = window_axis[:, None] * window_axis[None, :]
    unloaded_parameters = parameters.clone()
    unloaded_parameters[:, 0] = 0
    unloaded_fields = model(shape, unloaded_parameters)
    loss = (unloaded_fields[:, 2] / model.scales[3]).square().mean()
    previous_plastic = None
    for step in range(1, steps + 1):
        fraction = step / steps
        load_parameters = parameters.clone()
        load_parameters[:, 0] = parameters[:, 0] * fraction
        fields = checkpoint(model, shape, load_parameters, use_reentrant=False)
        step_fields = torch.cat([fields[:, :, y, x] for y, x in patches])
        if previous_plastic is not None:
            nonmonotone = F.relu(previous_plastic - step_fields[:, 2]) / model.scales[3]
            loss = loss + nonmonotone.square().mean() / steps
        previous_plastic = step_fields[:, 2]
        displacement = branch(local_shape, step_fields, local_material, fraction, depth)
        # Impose the contact-derived normal displacement at the free surface;
        # fade it with the same far-field window used by the displacement ansatz.
        share = parameters[:, 1] * (1 - material[:, 1].square()) / material[:, 0]
        surface_target = (share[:, None, None] * step_fields[:, 1] + step_fields[:, 2]) * lateral_window
        vertical = torch.cat((surface_target[:, None], displacement[:, 1:, :, :, 2]), dim=1)
        displacement = torch.cat((displacement[..., :2], vertical[..., None]), dim=-1)
        next_strain = displacement_strain(displacement, model.dx, model.dy, dz)
        stress, plastic, alpha = j2_radial_return(
            next_strain - strain, stress, plastic, alpha, e, nu, q, tangent)
        strain = next_strain
        # stress axes: patch, depth, y, x, stress-row, stress-column.
        # pressure_scale has shape (1,), so reshape to six axes for broadcasting.
        stress_scale = pressure_scale.reshape(1, 1, 1, 1, 1, 1)
        normalized_stress = stress / stress_scale
        if normalized_stress.shape != stress.shape:
            raise RuntimeError("J2 stress normalization changed the stress tensor shape.")
        # Full traction vector on z=0: zero tangential traction and -p normal
        # compression. The whole three-component surface condition is applied.
        surface_traction = normalized_stress[:, 0, :, :, :, 2]
        target_traction = torch.zeros_like(surface_traction)
        target_traction[..., 2] = (-step_fields[:, 0] * lateral_window
                                   / pressure_scale[:, None, None])
        traction = (surface_traction - target_traction).square().mean()
        dx_stress = torch.gradient(normalized_stress, spacing=(model.dx,), dim=(3,))[0]
        dy_stress = torch.gradient(normalized_stress, spacing=(model.dy,), dim=(2,))[0]
        dz_stress = torch.gradient(normalized_stress, spacing=(dz,), dim=(1,))[0]
        # div(sigma)_i = d(sigma_ix)/dx + d(sigma_iy)/dy + d(sigma_iz)/dz;
        # this retains all three momentum equations, not just vertical balance.
        divergence = (dx_stress[..., :, 0] + dy_stress[..., :, 1]
                      + dz_stress[..., :, 2])
        equilibrium = (depth * divergence[:, 1:-1, 1:-1, 1:-1]).square().mean()
        # Accumulated plastic strain at every force fraction must match that
        # fraction's predicted surface plastic displacement. The last step is
        # included as the terminal case; it does not stand in for the path.
        plastic_surface = -torch.trapezoid(plastic[..., 2, 2], dx=dz, dim=1)
        consistency = ((plastic_surface - step_fields[:, 2] * lateral_window)
                       / model.scales[3]).square().mean()
        loss = loss + (traction + equilibrium + consistency) / steps
    # The surface-plastic-displacement integral assumes the plastic zone ends
    # before the truncated bottom; penalize residual accumulated plastic strain.
    plastic_strain_scale = (model.scales[3] / depth).clamp_min(1e-6)
    bottom_plastic = (alpha[:, -1] / plastic_strain_scale).square().mean()
    return loss + bottom_plastic


def soft_materials(archive):
    result = {}
    with ZipFile(archive) as source:
        for name in sorted(source.namelist()):
            if name.endswith("/parameters.mat"):
                parameter = loadmat(BytesIO(source.read(name)), simplify_cells=True)["parameters"]
                values = [float(parameter[k]) for k in ("E1", "n1", "Q1", "T1")]
                validate_j2_parameters(values[0], values[1], values[2], values[3])
                result[int(parameter["case_index"])] = values
    return result


class Spectral2D(nn.Module):
    """标准二维 FNO 频域层。"""

    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        self.weights = nn.Parameter(torch.randn(2, width, width, modes, modes, 2) * .02)

    def forward(self, x):
        spectrum = torch.fft.rfft2(x)
        filtered = torch.zeros_like(spectrum)
        ny = x.shape[-2]
        x_modes = min(self.modes, spectrum.shape[-1])
        y_modes = (min(self.modes, (ny + 1) // 2), min(self.modes, ny // 2))
        for index, count in enumerate(y_modes):
            if count == 0:
                continue
            y_band = slice(count) if index == 0 else slice(-count, None)
            weight = torch.view_as_complex(self.weights[index, :, :, :count, :x_modes].contiguous())
            filtered[:, :, y_band, :x_modes] = torch.einsum(
                "biyx,ioyx->boyx", spectrum[:, :, y_band, :x_modes], weight
            )
        return torch.fft.irfft2(filtered, s=x.shape[-2:])


def fourier_coordinates(size, device):
    rng = np.random.default_rng(42)
    bands = np.concatenate([rng.normal(size=(2, 12)) * scale for scale in (.5, 2., 8.)], axis=1)
    ny, nx = (size, size) if isinstance(size, (int, np.integer)) else size
    x = (np.arange(nx) + .5) / nx
    y = (np.arange(ny) + .5) / ny
    xy = np.stack(np.meshgrid(x, y), axis=-1)
    coordinates = torch.as_tensor(2 * xy - 1, dtype=torch.float32, device=device)
    frequencies = torch.as_tensor(bands, dtype=torch.float32, device=device)
    phase = 2 * torch.pi * (coordinates @ frequencies)
    return torch.cat((phase.sin(), phase.cos()), dim=-1).permute(2, 0, 1)


def equivalent_parameters(raw):
    if not all(np.isfinite(raw[key]) for key in RAW_INPUT_KEYS):
        raise ValueError("Load and material parameters must be finite.")
    if min(raw["F"], raw["E1"], raw["E2"], raw["Q1"]) <= 0 or raw["T1"] < 0:
        raise ValueError("Invalid load, modulus, yield strength or tangent modulus.")
    if not (-1 < raw["n1"] < 0.5 and -1 < raw["n2"] < 0.5):
        raise ValueError("Both Poisson ratios must be between -1 and 0.5.")
    validate_j2_parameters(raw["E1"], raw["n1"], raw["Q1"], raw["T1"])
    return np.array([raw["F"], effective_modulus(raw), raw["n1"], raw["Q1"], raw["T1"]],
                    dtype=np.float32)


def read_cases(archive, size, *, dx=None, dy=None, progress=False, case_ids=None):
    files = (("equivalent_surface", "h_equivalent"),
             ("pressure_distribution", "P"),
             ("equivalent_elastic_displacement", "u_elastic_equivalent"),
             ("equivalent_plastic_displacement", "u_plastic_equivalent"))
    with ZipFile(archive) as source:
        parameter_files = [name for name in sorted(source.namelist())
                           if name.endswith("/parameters.mat")]
        total_cases = len(parameter_files)
        for case_number, name in enumerate(parameter_files, 1):
            folder = name.rsplit("/", 1)[0]
            parameter = loadmat(BytesIO(source.read(name)), simplify_cells=True)["parameters"]
            case_id = int(parameter["case_index"])
            if case_ids is not None and case_id not in case_ids:
                continue
            fields = []
            original_grid = None
            for file, key in files:
                with h5py.File(BytesIO(source.read(f"{folder}/{file}.mat"))) as mat:
                    field = np.asarray(mat[key]).T
                if original_grid is None:
                    original_grid = field.shape
                if field.shape != original_grid or not np.isfinite(field).all():
                    raise ValueError(f"Invalid grid or nonfinite values in {folder}/{file}.mat")
                if field.shape != (size, size):
                    raise ValueError(f"{folder}/{file}.mat 的原始网格为 {field.shape}，"
                                     f"与 --size {size} 不一致，请使用原始网格尺寸。")
                fields.append(field.astype(np.float32))
            grid = parameter["grid"]
            stored_spacing = (float(grid["dx"]), float(grid["dy"]))
            spacing = (stored_spacing[0] if dx is None else float(dx),
                       stored_spacing[1] if dy is None else float(dy))
            if not np.allclose(spacing, stored_spacing, rtol=1e-6, atol=0):
                raise ValueError(f"{folder}: 手动 DX/DY 与 MATLAB 标签的网格间距不一致。"
                                 "修改物理间距后需要对应网格上的参考标签。")
            values = equivalent_parameters(parameter)
            if not np.isclose(effective_modulus(parameter), parameter["E"], rtol=1e-10, atol=0):
                raise ValueError(f"Stored equivalent modulus disagrees with two-material compliance in {folder}")
            if not np.isfinite(spacing).all() or min(spacing) <= 0:
                raise ValueError(f"Invalid grid in {folder}")
            if progress and (case_number % 10 == 0 or case_number == total_cases):
                print(f"Loaded data cases {case_number}/{total_cases}.", flush=True)
            yield case_id, torch.from_numpy(np.stack(fields)), torch.from_numpy(values), spacing


def conv_block(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.GELU(),
                         nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.GELU())


class ResidualBlock(nn.Module):
    """Small HRNet branch block with an identity or projected residual."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (nn.Identity() if in_channels == out_channels and stride == 1
                     else nn.Conv2d(in_channels, out_channels, 1, stride=stride))

    def forward(self, x):
        residual = self.skip(x)
        x = F.gelu(self.conv1(x))
        return F.gelu(self.conv2(x) + residual)


class HRNet(nn.Module):
    """Two-resolution HRNet: full-resolution and half-resolution streams stay parallel."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(ResidualBlock(6, 16), ResidualBlock(16, 16))
        self.low_transition = nn.Sequential(
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(), ResidualBlock(32, 32))
        self.high_blocks = nn.ModuleList(ResidualBlock(16, 16) for _ in range(2))
        self.low_blocks = nn.ModuleList(ResidualBlock(32, 32) for _ in range(2))
        self.low_to_high = nn.ModuleList(nn.Conv2d(32, 16, 1) for _ in range(2))
        self.high_to_low = nn.ModuleList(
            nn.Conv2d(16, 32, 3, stride=2, padding=1) for _ in range(2))
        self.output = nn.Sequential(nn.Conv2d(16 + 32, 16, 1), nn.GELU())

    def forward(self, physical):
        high = self.stem(physical)
        low = self.low_transition(high)
        for high_block, low_block, low_to_high, high_to_low in zip(
                self.high_blocks, self.low_blocks, self.low_to_high, self.high_to_low):
            high_features = high_block(high)
            low_features = low_block(low)
            low_context = F.interpolate(low_to_high(low_features), size=high_features.shape[-2:],
                                        mode="bilinear", align_corners=False)
            high_context = high_to_low(high_features)
            if high_context.shape[-2:] != low_features.shape[-2:]:
                high_context = F.interpolate(high_context, size=low_features.shape[-2:],
                                             mode="bilinear", align_corners=False)
            high = F.gelu(high_features + low_context)
            low = F.gelu(low_features + high_context)
        low = F.interpolate(low, size=high.shape[-2:], mode="bilinear", align_corners=False)
        return self.output(torch.cat((high, low), dim=1))


class PressureRefinement(nn.Module):
    """Full-resolution pressure correction without spatial pooling."""

    def __init__(self):
        super().__init__()
        self.lift = nn.Conv2d(35, 16, 3, padding=1)
        self.blocks = nn.ModuleList(conv_block(16, 16) for _ in range(2))
        self.output = nn.Conv2d(16, 1, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        x = F.gelu(self.lift(x))
        for block in self.blocks:
            x = x + block(x)
        return self.output(x)[:, 0]


def checkpoint_local_architecture(checkpoint):
    """Read architecture metadata and reject checkpoints that require removed U-Net code."""
    architecture = checkpoint.get("local_architecture")
    if architecture is None:
        if checkpoint.get("local_unet", False):
            raise ValueError("This checkpoint uses the removed U-Net local branch; retrain it with HRNet.")
        architecture = "shallow"
    if architecture not in ("hrnet", "shallow"):
        raise ValueError(f"Unsupported checkpoint local architecture: {architecture}")
    return architecture


def checkpoint_model_state(checkpoint, architecture):
    """Migrate the former HRNet state-dict prefix to the renamed local_features module."""
    state = checkpoint["model"]
    if architecture != "hrnet" or not any(key.startswith("local_unet.") for key in state):
        return state
    return {("local_features." + key[len("local_unet."):]
             if key.startswith("local_unet.") else key): value
            for key, value in state.items()}


class TerminalModel(nn.Module):
    """Learn pressure and plastic displacement, with elastic displacement fixed by Green."""

    def __init__(self, size, dx, dy, scales, device, *, sparse_pressure=True,
                 local_architecture="hrnet",
                 pressure_refinement=False, operator="fourier", wavelet_tree="single",
                 green_kernel="matlab", spatial_wavelet=False, split_heads=False,
                 cross_scale_wavelet=False):
        super().__init__()
        self.dx, self.dy = dx, dy
        self.area = dx * dy
        self.sparse_pressure = sparse_pressure # 稀疏压力输出
        grid = (size, size) if isinstance(size, (int, np.integer)) else tuple(size)
        validate_surface_grid(grid)
        self.register_buffer("coordinates", fourier_coordinates(grid, device), persistent=False)
        self.green_kernel = green_kernel
        kernel = displacement_kernel(grid, dx, dy, convention=green_kernel)
        self.register_buffer("green", torch.as_tensor(kernel, dtype=torch.complex64, device=device),
                             persistent=False)
        self.register_buffer("scales", torch.as_tensor(scales, dtype=torch.float32, device=device))
        self.register_buffer("parameter_scale", self.scales.new_tensor([1000., 1e5, 1., 1e3, 1e4]),
                             persistent=False)
        self.lift = nn.Conv2d(78, 12, 1)
        if operator not in OPERATOR_LAYOUTS or wavelet_tree not in ("single", "full"):
            raise ValueError(f"Unsupported operator/tree: {operator}/{wavelet_tree}")
        if cross_scale_wavelet and operator == "fourier":
            raise ValueError("Cross-scale wavelet fusion requires a wavelet operator block.")
        self.operator = operator
        self.wavelet_tree = wavelet_tree
        self.spatial_wavelet = spatial_wavelet
        self.cross_scale_wavelet = cross_scale_wavelet
        self.split_heads = split_heads
        kernels = {"fourier": lambda: Spectral2D(12, 8),
                   "wavelet": lambda: WaveletIntegral2D(12, wavelet_tree, spatial=spatial_wavelet,
                                                        cross_scale=cross_scale_wavelet),
                   "pointwise": lambda: None}
        self.spectral = nn.ModuleList(kernels[layer]() for layer in OPERATOR_LAYOUTS[operator])
        self.pointwise = nn.ModuleList(nn.Conv2d(12, 12, 1) for _ in self.spectral)
        if local_architecture not in ("hrnet", "shallow"):
            raise ValueError(f"Unknown local feature architecture: {local_architecture}")
        self.local_architecture = local_architecture
        self.local_features = HRNet() if local_architecture == "hrnet" else None
        if self.local_features is None:
            self.fine = nn.Conv2d(6, 8, 3, padding=1)
            self.coarse = nn.Conv2d(8, 8, 3, padding=1)
        if split_heads:
            self.pressure_head = nn.Sequential(nn.Conv2d(28, 16, 3, padding=1), nn.GELU(),
                                               nn.Conv2d(16, 1, 1))
            self.plastic_head = nn.Sequential(nn.Conv2d(28, 16, 1), nn.GELU(), nn.Conv2d(16, 1, 1))
        else:
            self.head = nn.Conv2d(28, 2, 1)
        self.refinement = PressureRefinement() if pressure_refinement else None
        self.to(device)

    def physical_features(self, shape, parameters):
        _, ny, nx = shape.shape
        material = (parameters / self.parameter_scale)[:, :, None, None].expand(-1, -1, ny, nx)
        return torch.cat((shape[:, None] / self.scales[0], material), dim=1)

    def operator_features(self, physical):
        batch = physical.shape[0]
        x = self.lift(torch.cat((physical, self.coordinates[None].expand(batch, -1, -1, -1)), dim=1))
        for spectral, pointwise in zip(self.spectral, self.pointwise):
            local_update = pointwise(x)
            x = F.gelu(local_update if spectral is None else spectral(x) + local_update)
        return x

    def output_scores(self, physical, x):
        if self.local_features is not None:
            local = self.local_features(physical)
        else:
            fine = F.gelu(self.fine(physical))
            coarse = F.gelu(self.coarse(F.avg_pool2d(fine, 2)))
            up = F.interpolate(coarse, size=physical.shape[-2:], mode="bilinear", align_corners=False)
            local = torch.cat((fine, up), dim=1)
        fused = torch.cat((x, local), dim=1)
        if self.split_heads:
            pressure_scores = self.pressure_head(fused)[:, 0]
            plastic = self.plastic_head(fused)[:, 0]
        else:
            pressure_scores, plastic = self.head(fused).unbind(dim=1)
        if self.refinement is not None:
            correction_input = torch.cat((physical, fused, pressure_scores[:, None]), dim=1)
            if correction_input.shape[1] != self.refinement.lift.in_channels:
                raise RuntimeError(f"Pressure refinement expected {self.refinement.lift.in_channels} channels, "
                                   f"received {correction_input.shape[1]}.")
            pressure_scores = pressure_scores + self.refinement(correction_input)
        return pressure_scores, plastic

    def fields_from_scores(self, pressure_scores, plastic, parameters, area, green):
        ny, nx = pressure_scores.shape[-2:]
        load = parameters[:, 0, None, None]
        if self.sparse_pressure:
            relative_pressure = pressure_simplex(pressure_scores)
            pressure = relative_pressure * (load /
                                            (area * relative_pressure.sum(dim=(-2, -1), keepdim=True)))
        else:
            relative_pressure = normalized_softplus(pressure_scores)
            pressure = relative_pressure * (load / (area * ny * nx))
        wide = torch.cat((pressure, pressure.flip((-1,))), dim=-1)
        mirrored = torch.cat((wide, wide.flip((-2,))), dim=-2)
        displacement = torch.fft.irfft2(torch.fft.rfft2(mirrored) * green, s=(2 * ny, 2 * nx))
        elastic = displacement[:, :ny, :nx] / parameters[:, 1, None, None]
        return torch.stack((pressure, elastic, F.softplus(plastic) * self.scales[3]), dim=1)

    def forward(self, shape, parameters):
        physical = self.physical_features(shape, parameters)
        scores = self.output_scores(physical, self.operator_features(physical))
        return self.fields_from_scores(*scores, parameters, self.area, self.green)


def normalized_softplus(scores):
    """Normalize softplus pressure scores to mean one without losing tiny weights."""
    flat = scores.flatten(1)
    if flat.dtype in (torch.float16, torch.bfloat16):
        flat = flat.float()
    # log(softplus(x)) approaches x in the negative tail. Clamp the unused
    # branch before log so both branches also have finite backward values.
    cutoff = -20.
    log_weights = torch.where(flat < cutoff, flat, F.softplus(flat.clamp_min(cutoff)).log())
    return (log_weights.softmax(dim=1) * flat.shape[1]).reshape_as(scores)


def pressure_simplex(scores):
    """Project each field onto the nonnegative simplex with mean one."""
    flat = scores.flatten(1)
    ordered = flat.sort(dim=-1, descending=True).values
    # Center before summation to avoid cancelling a large common logit offset.
    maximum = ordered[:, :1]
    ordered = ordered - maximum
    ranks = torch.arange(1, flat.shape[-1] + 1, device=flat.device, dtype=flat.dtype)
    thresholds = (ordered.cumsum(dim=-1) - flat.shape[-1]) / ranks
    count = (ordered > thresholds).sum(dim=-1, keepdim=True).clamp_min(1)
    threshold = thresholds.gather(-1, count - 1)
    return (flat - maximum - threshold).clamp_min(0).reshape_as(scores)


def fb_contact_loss(predicted, initial_gap, scales):
    """Evaluate planar unilateral contact on the predicted terminal fields."""
    if predicted.ndim != 4 or predicted.shape[1] != 3:
        raise ValueError("FB loss expects predicted fields with shape (batch, 3, y, x).")
    if initial_gap.shape != predicted[:, 0].shape:
        raise ValueError("FB loss requires an initial gap matching the predicted spatial grid.")
    pressure, elastic, plastic = predicted.unbind(dim=1)
    deformed_gap = initial_gap + elastic + plastic
    active = pressure > 0
    count = active.sum(dim=(-2, -1), keepdim=True)
    if (count == 0).any():
        raise ValueError("FB gap requires at least one positive-pressure cell per sample.")
    approach = deformed_gap.masked_fill(~active, 0).sum(dim=(-2, -1), keepdim=True) / count
    gap = (deformed_gap - approach) / scales[0]
    pressure = pressure / scales[1]
    # Scaled, lightly smoothed hypot avoids overflow in p² + g² and has finite
    # derivatives at the complementarity point (p, g) = (0, 0).
    epsilon = torch.finfo(pressure.dtype).eps
    magnitude = torch.maximum(pressure.abs(), gap.abs()).clamp_min(epsilon)
    norm = magnitude * torch.sqrt((pressure / magnitude).square() + (gap / magnitude).square()
                                  + epsilon ** 2)
    fb = norm - pressure - gap
    return fb.square().mean()


def data_loss(predicted, target, scales, *, field_weights=(1., 1., 1.),
              auxiliary_weight=1.0, initial_gap=None, fb_weight=0.1, isolation_weight=0.0):
    field_mse = ((predicted - target) / scales[None, 1:, None, None]).square().mean(dim=(0, 2, 3))
    supervised = (field_mse * field_mse.new_tensor(field_weights)).sum()
    pressure = predicted[:, 0]
    active = target[:, 0] > 0
    outside_load = (pressure * ~active).sum(dim=(-2, -1))
    total_load = pressure.sum(dim=(-2, -1)).clamp_min(torch.finfo(pressure.dtype).tiny)
    leakage = (outside_load / total_load).mean()
    loss = supervised + auxiliary_weight * leakage
    if isolation_weight:
        ny, nx = pressure.shape[-2:]
        padded = F.pad(pressure, (1, 1, 1, 1))
        neighbors = torch.maximum(padded[:, :ny, 1:nx + 1], padded[:, 2:, 1:nx + 1])
        neighbors = torch.maximum(neighbors, padded[:, 1:ny + 1, :nx])
        neighbors = torch.maximum(neighbors, padded[:, 1:ny + 1, 2:])
        # Preserve isolated contacts supported by the reference data.
        isolated = F.relu(pressure - neighbors) * ~active
        loss = loss + isolation_weight * (isolated.sum(dim=(-2, -1)) / total_load).mean()
    if fb_weight:
        if initial_gap is None:
            raise ValueError("FB loss requires the initial equivalent gap.")
        loss = loss + fb_weight * fb_contact_loss(predicted, initial_gap, scales)
    return loss


@torch.no_grad()
def score(model, samples, device, **loss_options):
    result = []
    for number, fields, parameters, _ in samples:
        fields, parameters = fields.to(device), parameters.to(device)
        predicted = model(fields[None, 0], parameters[None])[0]
        rel_l2 = (predicted - fields[1:]).flatten(1).norm(dim=1) / fields[1:].flatten(1).norm(dim=1).clamp_min(1e-12)
        load_error = abs(float(predicted[0].sum(dtype=torch.float64)) * model.area / float(parameters[0]) - 1)
        result.append((number, float(data_loss(predicted[None], fields[None, 1:], model.scales,
                                               initial_gap=fields[None, 0], **loss_options)),
                       rel_l2.tolist(), load_error))
    return result


def train(args):
    print(f"Reading training data from {args.archive} ...", flush=True)
    data_started = time.perf_counter()
    cases = list(read_cases(args.archive, args.size, dx=args.dx, dy=args.dy, progress=True))
    print(f"Read {len(cases)} cases in {time.perf_counter() - data_started:.1f}s.", flush=True)
    if len(cases) < 5 or len({case[0] for case in cases}) != len(cases):
        raise ValueError("At least five distinct cases are required.")
    spacing = cases[0][3]
    if any(case[3] != spacing for case in cases):
        raise ValueError("Training cases must share the same physical grid spacing.")
    generator = np.random.default_rng(42)
    indices = generator.permutation(len(cases))
    held_out = max(1, len(cases) // 10)
    test = [cases[i] for i in indices[:held_out]]
    validation = [cases[i] for i in indices[held_out:2 * held_out]]
    training = [cases[i] for i in indices[2 * held_out:]]
    scales = torch.stack([c[1].square().mean(dim=(1, 2)) for c in training]).mean(0).sqrt().clamp_min(1e-12)
    source = None
    if args.refine_pressure_from:
        source = torch.load(args.refine_pressure_from, map_location="cpu", weights_only=True)
        if (source["size"] != args.size or tuple(source["spacing"]) != spacing
                or source["validation_ids"] != [c[0] for c in validation]
                or source["test_ids"] != [c[0] for c in test]):
            raise ValueError("Pressure refinement requires the original checkpoint grid and data split.")
        scales = source["model"]["scales"]
    initialization = None
    if args.init_cross_scale_from:
        initialization = torch.load(args.init_cross_scale_from, map_location="cpu", weights_only=True)
        if (initialization["size"] != args.size or tuple(initialization["spacing"]) != spacing
                or initialization["validation_ids"] != [c[0] for c in validation]
                or initialization["test_ids"] != [c[0] for c in test]):
            raise ValueError("Cross-scale initialization requires the original checkpoint grid and data split.")
        scales = initialization["model"]["scales"]
    sparse_pressure = source.get("sparse_pressure", False) if source else args.pressure_head == "simplex"
    if args.fb_weight > 0 and not sparse_pressure:
        raise ValueError("FB contact loss requires a pressure head that can output exact zeros; "
                         "use --pressure-head simplex or set --fb-weight 0.")
    local_architecture = checkpoint_local_architecture(source) if source else "hrnet"
    model = TerminalModel(args.size, *spacing, scales, args.device,
                          sparse_pressure=sparse_pressure,
                          local_architecture=local_architecture,
                          pressure_refinement=source is not None,
                          operator=source.get("operator", "fourier") if source else args.operator,
                          wavelet_tree=source.get("wavelet_tree", "single") if source else args.wavelet_tree,
                          green_kernel=source.get("green_kernel", "matlab") if source else args.green_kernel,
                          spatial_wavelet=source.get("spatial_wavelet", False) if source else args.wavelet_kernel == "spatial",
                          split_heads=source.get("split_heads", False) if source else args.split_heads,
                          cross_scale_wavelet=(source.get("cross_scale_wavelet", False)
                                               if source else args.cross_scale_wavelet))
    if initialization is not None:
        compatible = (initialization.get("operator", "fourier") == model.operator
                      and initialization.get("wavelet_tree", "single") == model.wavelet_tree
                      and initialization.get("spatial_wavelet", False) == model.spatial_wavelet
                      and initialization.get("split_heads", False) == model.split_heads
                      and initialization.get("green_kernel", "matlab") == model.green_kernel
                      and initialization.get("sparse_pressure", False) == model.sparse_pressure
                      and checkpoint_local_architecture(initialization) == model.local_architecture
                      and not initialization.get("pressure_refinement", False)
                      and not initialization.get("cross_scale_wavelet", False))
        if not compatible:
            raise ValueError("Initialization must match the model settings before adding cross-scale fusion.")
        incompatible = model.load_state_dict(checkpoint_model_state(initialization, local_architecture), strict=False)
        missing_links = {key for key in model.state_dict() if ".scale_links." in key}
        if set(incompatible.missing_keys) != missing_links or incompatible.unexpected_keys:
            raise ValueError("The initialization checkpoint differs outside the new scale links.")
    if source is not None:
        incompatible = model.load_state_dict(checkpoint_model_state(source, local_architecture), strict=False)
        expected_missing = ([] if source.get("pressure_refinement") else
                            [key for key in model.state_dict() if key.startswith("refinement.")])
        if sorted(incompatible.missing_keys) != sorted(expected_missing) or incompatible.unexpected_keys:
            raise ValueError("Checkpoint architecture does not match pressure refinement.")
        model.requires_grad_(False)
        model.refinement.requires_grad_(True)
    loss_options = dict(field_weights=tuple(args.data_weights), auxiliary_weight=args.auxiliary_weight,
                        fb_weight=args.fb_weight, isolation_weight=args.isolation_weight)

    def data_objective(number, fields, parameters):
        predicted = model(fields[None, 0], parameters[None])
        return data_loss(predicted, fields[None, 1:], model.scales,
                         initial_gap=fields[None, 0], **loss_options)

    def run_adam_epoch(stage, epoch, total_epochs, objective_fn, optimizer):
        model.train()
        order = generator.permutation(len(training))
        batch_count = (len(order) + args.batch_size - 1) // args.batch_size
        print(f"{stage} epoch {epoch}/{total_epochs} started: {len(order)} cases, "
              f"{batch_count} batches.", flush=True)
        for start in range(0, len(order), args.batch_size):
            batch_index = start // args.batch_size + 1
            batch = [training[index] for index in order[start:start + args.batch_size]]
            fields = torch.stack([case[1] for case in batch]).to(args.device)
            parameters = torch.stack([case[2] for case in batch]).to(args.device)
            optimizer.zero_grad()
            batch_started = time.perf_counter()
            print(f"{stage} {epoch}/{total_epochs} batch {batch_index}/{batch_count} started "
                  f"({len(batch)} cases).", flush=True)
            # Accumulate the exact batch-mean gradient one sample at a time.
            # J2 retains a 32-step graph per sample; stacking all losses first
            # unnecessarily keeps every sample graph resident on the GPU.
            batch_loss = None
            for i, case in enumerate(batch):
                sample_loss = objective_fn(case[0], fields[i], parameters[i])
                (sample_loss / len(batch)).backward()
                detached_loss = sample_loss.detach()
                batch_loss = detached_loss if batch_loss is None else batch_loss + detached_loss
            optimizer.step()
            print(f"{stage} {epoch}/{total_epochs} batch {batch_index}/{batch_count} finished "
                  f"loss={float(batch_loss / len(batch)):.8g}, "
                  f"time={time.perf_counter() - batch_started:.1f}s.", flush=True)

    branch = J2TrainingBranch(args.j2_depth_points).to(args.device) if args.j2_weight else None
    materials = soft_materials(args.archive) if branch is not None else {}
    j2_options = dict(weight=args.j2_weight, steps=args.j2_steps, depth=args.j2_depth,
                      depth_points=args.j2_depth_points, patch_size=args.j2_patch_size,
                      sampling=args.j2_sampling)
    if args.warmup_epochs:
        warmup_parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
        warmup_optimizer = torch.optim.Adam(warmup_parameters, lr=args.learning_rate)
        warmup_best = float("inf")

        def validate_warmup(step):
            nonlocal warmup_best
            model.eval()
            results = score(model, validation, args.device, **loss_options)
            validation_loss = float(np.mean([entry[1] for entry in results]))
            pressure_error, elastic_error, plastic_error = np.mean([entry[2] for entry in results], axis=0)
            print(f"Warmup {step}/{args.warmup_epochs} validation loss={validation_loss:.10g} "
                  f"relative L2 p={pressure_error:.4%} ue={elastic_error:.4%} up={plastic_error:.4%}",
                  flush=True)
            selection_score = pressure_error if source is not None else validation_loss
            if selection_score < warmup_best:
                warmup_best = selection_score
                args.output.parent.mkdir(parents=True, exist_ok=True)
                torch.save(dict(model=model.state_dict(), size=args.size, spacing=spacing,
                                validation_ids=[c[0] for c in validation], test_ids=[c[0] for c in test],
                                validation_loss=validation_loss, optimizer="Warmup", step=step,
                                warmup_epochs=args.warmup_epochs,
                                sparse_pressure=model.sparse_pressure,
                                local_architecture=model.local_architecture,
                                operator=model.operator, wavelet_tree=model.wavelet_tree,
                                green_kernel=model.green_kernel,
                                spatial_wavelet=model.spatial_wavelet, split_heads=model.split_heads,
                                cross_scale_wavelet=model.cross_scale_wavelet,
                                pressure_refinement=model.refinement is not None,
                                loss_options=loss_options,
                                j2_options={**j2_options, "weight": 0.0, "normalizer": 1.0},
                                j2_branch=None), args.output)

        print(f"Starting data-only warmup for {args.warmup_epochs} epochs; "
              "J2 is enabled after warmup.", flush=True)
        validate_warmup(0)
        for warmup_epoch in range(1, args.warmup_epochs + 1):
            run_adam_epoch("Warmup", warmup_epoch, args.warmup_epochs,
                           data_objective, warmup_optimizer)
            validate_warmup(warmup_epoch)
        warmup_checkpoint = torch.load(args.output, map_location=args.device, weights_only=True)
        model.load_state_dict(warmup_checkpoint["model"])
        print(f"Warmup complete; restored best warmup checkpoint from epoch "
              f"{warmup_checkpoint['step']}.", flush=True)

    j2_normalizer = 1.0
    if branch is not None:
        number, fields, parameters, _ = training[0]
        fields, parameters = fields.to(args.device), parameters.to(args.device)
        material = fields.new_tensor(materials[number])[None]
        j2_started = time.perf_counter()
        print(f"Computing initial J2 normalizer ({args.j2_steps} load steps) ...", flush=True)
        with torch.no_grad():
            initial_j2 = j2_training_loss(
                model, branch, fields[None, 0], parameters[None], material,
                args.j2_steps, args.j2_depth, args.j2_patch_size, sampling=args.j2_sampling)
        if not torch.isfinite(initial_j2):
            raise RuntimeError("Initial J2 auxiliary loss is nonfinite.")
        j2_normalizer = max(float(initial_j2), 1.0)
        print(f"Initial J2 normalizer ready in {time.perf_counter() - j2_started:.1f}s.", flush=True)
    j2_options["normalizer"] = j2_normalizer
    print(f"J2 training options: {j2_options}", flush=True)
    last_terms = {}
    def objective(number, fields, parameters):
        predicted = model(fields[None, 0], parameters[None])
        loss = data_loss(predicted, fields[None, 1:], model.scales,
                         initial_gap=fields[None, 0], **loss_options)
        if branch is not None:
            material = fields.new_tensor(materials[number])[None]
            j2_loss = j2_training_loss(
                model, branch, fields[None, 0], parameters[None], material,
                args.j2_steps, args.j2_depth, args.j2_patch_size,
                terminal_pressure=predicted[0, 0], sampling=args.j2_sampling) / j2_normalizer
            last_terms["base"] = float(loss.detach())
            last_terms["j2_weighted"] = float((args.j2_weight * j2_loss).detach())
            loss = loss + args.j2_weight * j2_loss
        return loss

    trainable = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    if branch is not None:
        trainable += tuple(branch.parameters())
    optimizer = torch.optim.Adam(trainable, lr=args.learning_rate)
    best = float("inf")
    print(f"Loss weights: {loss_options}", flush=True)

    def validate(stage, step, total_steps, diagnostics=""):
        nonlocal best
        model.eval()
        results = score(model, validation, args.device, **loss_options)
        validation_loss = float(np.mean([entry[1] for entry in results]))
        pressure_error, elastic_error, plastic_error = np.mean([entry[2] for entry in results], axis=0)
        print(f"{stage} {step}/{total_steps} validation loss={validation_loss:.10g} "
              f"relative L2 p={pressure_error:.4%} ue={elastic_error:.4%} up={plastic_error:.4%}"
              f"{diagnostics}", flush=True)
        if last_terms:
            print(f"Last training sample base loss={last_terms['base']:.6g} "
                  f"weighted J2 loss={last_terms['j2_weighted']:.6g}", flush=True)
        selection_score = pressure_error if source is not None else validation_loss
        if selection_score < best:
            best = selection_score
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(model=model.state_dict(), size=args.size, spacing=spacing,
                            validation_ids=[c[0] for c in validation], test_ids=[c[0] for c in test],
                            validation_loss=validation_loss, optimizer=stage, step=step,
                            warmup_epochs=args.warmup_epochs,
                            sparse_pressure=model.sparse_pressure,
                            local_architecture=model.local_architecture,
                            operator=model.operator, wavelet_tree=model.wavelet_tree,
                            green_kernel=model.green_kernel,
                            spatial_wavelet=model.spatial_wavelet, split_heads=model.split_heads,
                            cross_scale_wavelet=model.cross_scale_wavelet,
                            pressure_refinement=model.refinement is not None,
                            loss_options=loss_options, j2_options=j2_options,
                            j2_branch=None if branch is None else branch.state_dict()), args.output)

    if source is not None or initialization is not None:
        validate("Baseline", 0, args.epochs)
    for epoch in range(1, args.epochs + 1):
        run_adam_epoch("Adam", epoch, args.epochs, objective, optimizer)
        validate("Adam", epoch, args.epochs)
    if not np.isfinite(best):
        raise RuntimeError("Training produced no finite validation score.")
    best_checkpoint = torch.load(args.output, map_location=args.device, weights_only=True)
    model.load_state_dict(best_checkpoint["model"])
    if branch is not None:
        branch.load_state_dict(best_checkpoint["j2_branch"])
    if args.lbfgs_steps:
        lbfgs = torch.optim.LBFGS(trainable, max_iter=1, line_search_fn="strong_wolfe")

        def closure():
            lbfgs.zero_grad()
            total = model.scales.new_zeros(())
            # 固定顺序、固定完整训练集；strong-Wolfe 每次重调 closure 得到同一目标。
            for number, fields, parameters, _ in training:
                fields, parameters = fields.to(args.device), parameters.to(args.device)
                loss = objective(number, fields, parameters) / len(training)
                loss.backward()
                total += loss.detach()
            gradient_norm = torch.sqrt(sum(
                parameter.grad.detach().square().sum()
                for parameter in trainable if parameter.grad is not None
            ))
            if not torch.isfinite(total) or not torch.isfinite(gradient_norm):
                raise RuntimeError("L-BFGS closure produced a nonfinite objective or gradient.")
            closure_diagnostics["gradient_norm"] = float(gradient_norm)
            closure_diagnostics["objective"] = float(total)
            return total

        closure_diagnostics = {}
        for step in range(1, args.lbfgs_steps + 1):
            model.train()
            state = lbfgs.state[trainable[0]]
            evaluations = state.get("func_evals", 0)
            before = torch.nn.utils.parameters_to_vector(trainable).detach()
            training_loss = float(lbfgs.step(closure))
            after = torch.nn.utils.parameters_to_vector(trainable).detach()
            update = float((after - before).abs().max())
            validate("L-BFGS", step, args.lbfgs_steps,
                     f" training loss before step={training_loss:.10g}"
                     f" max parameter change={update:.12e}"
                     f" grad norm={closure_diagnostics.get('gradient_norm', float('nan')):.6e}"
                     f" closure evaluations={state.get('func_evals', 0) - evaluations}"
                     f" final closure loss={closure_diagnostics.get('objective', float('nan')):.10g}")
        best_checkpoint = torch.load(args.output, map_location=args.device, weights_only=True)
        model.load_state_dict(best_checkpoint["model"])
        if branch is not None:
            branch.load_state_dict(best_checkpoint["j2_branch"])
    for number, _, rel_l2, load_error in score(model, test, args.device, **loss_options):
        print(f"Test case {number} relative L2 (p, ue, up)={rel_l2}; load error={load_error:.3e}", flush=True)


def validate_surface_grid(grid):
    if len(grid) != 2 or any(not isinstance(n, (int, np.integer)) or n < 2 for n in grid):
        raise ValueError("形貌网格的两个方向均需至少两个采样点。")


def use_coarse_to_fine(saved, grid, requested):
    return all(n > saved["size"] for n in grid) if requested is None else requested


def prediction_spacing(saved, grid, spacing=None, *, coarse_to_fine=None):
    """Resolve cell spacing for a uniform grid covering the checkpoint domain."""
    original = (saved["size"], saved["size"])
    validate_surface_grid(grid)
    coarse_to_fine = use_coarse_to_fine(saved, grid, coarse_to_fine)
    if coarse_to_fine and any(n < original_n for n, original_n in zip(grid, original)):
        raise ValueError(f"粗到细预测要求输入网格各轴至少有 {saved['size']} 个采样点。")
    if coarse_to_fine and spacing is not None:
        if len(spacing) != 2 or not np.isfinite(spacing).all() or min(spacing) <= 0:
            raise ValueError("细网格的 dx、dy 必须为有限正值。")
        return tuple(spacing)
    if not coarse_to_fine and tuple(grid) != original and saved.get("operator", "fourier") == "fourier":
        raise ValueError(f"原 FNO 权重要求网格尺寸为 {original}。")
    dx, dy = saved["spacing"]
    ny, nx = grid
    expected = (dx * original[1] / nx, dy * original[0] / ny)
    if spacing is not None and (len(spacing) != 2 or not np.isfinite(spacing).all()
                                or not np.allclose(spacing, expected, rtol=1e-6, atol=0)):
        raise ValueError(f"输入网格应覆盖训练时的物理区域，当前尺寸要求 dx、dy 为 {expected}。")
    return expected if spacing is None else tuple(spacing)


def load_terminal_model(saved, device, *, grid=None, spacing=None):
    grid = (saved["size"], saved["size"]) if grid is None else tuple(grid)
    spacing = prediction_spacing(saved, grid, spacing, coarse_to_fine=False)
    local_architecture = checkpoint_local_architecture(saved)
    model = TerminalModel(grid, *spacing, saved["model"]["scales"], device,
                          sparse_pressure=saved.get("sparse_pressure", False),
                          local_architecture=local_architecture,
                          pressure_refinement=saved.get("pressure_refinement", False),
                          operator=saved.get("operator", "fourier"),
                          wavelet_tree=saved.get("wavelet_tree", "single"),
                          green_kernel=saved.get("green_kernel", "matlab"),
                          spatial_wavelet=saved.get("spatial_wavelet", False),
                          split_heads=saved.get("split_heads", False),
                          cross_scale_wavelet=saved.get("cross_scale_wavelet", False))
    model.load_state_dict(checkpoint_model_state(saved, local_architecture))
    return model.eval()


@torch.inference_mode()
def infer_terminal_fields(saved, shape, values, device, *, grid_spacing=None, coarse_to_fine=None):
    coarse_to_fine = use_coarse_to_fine(saved, shape.shape, coarse_to_fine)
    spacing = prediction_spacing(saved, shape.shape, grid_spacing, coarse_to_fine=coarse_to_fine)
    surface = torch.as_tensor(shape, device=device)[None]
    parameters = torch.as_tensor(values, device=device)[None]
    if not coarse_to_fine:
        model = load_terminal_model(saved, device, grid=shape.shape, spacing=spacing)
        return model(surface, parameters)[0].cpu().numpy()

    # Reuse the checkpoint's normalized coordinate lattice for the global operator.
    # Both image grids cover the physical footprint of the input surface.
    model = load_terminal_model(saved, device)
    size = saved["size"]
    coarse = F.interpolate(surface[:, None], size=(size, size), mode="bilinear",
                           align_corners=False, antialias=True)[:, 0]
    global_features = model.operator_features(model.physical_features(coarse, parameters))
    global_features = F.interpolate(global_features, size=shape.shape, mode="bilinear",
                                    align_corners=False)
    pressure_scores = torch.empty_like(surface)
    plastic = torch.empty_like(surface)
    ny, nx = shape.shape
    tile_size, halo = 256, 48
    for y in range(0, ny, tile_size):
        y_end = min(y + tile_size, ny)
        top, bottom = max(0, y - halo), min(ny, y_end + halo)
        for x in range(0, nx, tile_size):
            x_end = min(x + tile_size, nx)
            left, right = max(0, x - halo), min(nx, x_end + halo)
            region = (slice(None), slice(top, bottom), slice(left, right))
            physical = model.physical_features(surface[region], parameters)
            local_scores = model.output_scores(physical, global_features[:, :, top:bottom, left:right])
            core = (slice(None), slice(y - top, y_end - top), slice(x - left, x_end - left))
            pressure_scores[:, y:y_end, x:x_end] = local_scores[0][core]
            plastic[:, y:y_end, x:x_end] = local_scores[1][core]

    dx, dy = spacing
    green = torch.as_tensor(displacement_kernel(shape.shape, dx, dy, convention=model.green_kernel),
                            dtype=model.green.dtype, device=device)
    return model.fields_from_scores(pressure_scores, plastic, parameters, dx * dy, green)[0].cpu().numpy()


def predict_fields(checkpoint, shape, raw_parameters, device, *, grid_spacing=None, coarse_to_fine=None):
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    shape = np.asarray(shape, dtype=np.float32)
    values = equivalent_parameters(raw_parameters)
    if grid_spacing is None:
        raise ValueError("必须提供输入网格间距 grid_spacing=(dx, dy)。")
    if shape.ndim != 2 or not np.isfinite(shape).all():
        raise ValueError("形貌必须是有限的二维数组。")
    output = infer_terminal_fields(saved, shape, values, device, grid_spacing=grid_spacing,
                                   coarse_to_fine=coarse_to_fine)
    return dict(zip(FIELDS, output))


def predict(args):
    with np.load(args.input) as data:
        if "dx" not in data or "dy" not in data:
            raise ValueError("预测 NPZ 必须包含 dx、dy 网格间距。")
        fields = predict_fields(args.checkpoint, data["h_equivalent"],
                                {key: float(data[key]) for key in RAW_INPUT_KEYS}, args.device,
                                grid_spacing=(float(data["dx"]), float(data["dy"])),
                                coarse_to_fine=args.coarse_to_fine)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--size", type=int, default=512, help="Original data grid size; fields are never resampled.")
    parser.add_argument("--dx", type=float, default=DX, help="Training cell width in mm.")
    parser.add_argument("--dy", type=float, default=DY, help="Training cell height in mm.")
    parser.add_argument("--warmup-epochs", type=int, default=100,
                        help="Data/contact-only pretraining epochs before the joint training stage; 0 disables it.")
    parser.add_argument("--epochs", type=int, default=500,
                        help="Joint/full-training epochs after warmup.")
    parser.add_argument("--batch-size", type=int, default=20,
                        help="Number of cases per Adam update; L-BFGS uses the fixed full training set.")
    parser.add_argument("--lbfgs-steps", type=int, default=0,
                        help="L-BFGS outer steps after Adam; 0 skips this stage.")
    parser.add_argument("--data-weights", nargs=3, type=float, default=(1., 1., 1.),
                        metavar=("P", "UE", "UP"), help="Weights for pressure, elastic and plastic data MSE.")
    parser.add_argument("--auxiliary-weight", type=float, default=1.0,
                        help="Weight for reference noncontact-region load leakage.")
    parser.add_argument("--fb-weight", type=float, default=0.1,
                        help="Weight for planar Fischer–Burmeister contact loss; 0 disables it.")
    parser.add_argument("--pressure-head", choices=("softplus", "simplex"), default="simplex",
                        help="Pressure mapping used in both training and the saved checkpoint.")
    parser.add_argument("--operator", choices=OPERATOR_LAYOUTS, default="wavelet",
                        help="Operator branch for new training. Refinement inherits the source branch.")
    parser.add_argument("--wavelet-tree", choices=("single", "full"), default="single",
                        help="Approximation-only recursion or a full wavelet packet tree.")
    parser.add_argument("--wavelet-kernel", choices=("spatial", "pointwise"), default="spatial")
    parser.add_argument("--cross-scale-wavelet", action=argparse.BooleanOptionalAction,
                        help="Exchange adjacent levels in the spatial single-tree operator.")
    parser.add_argument("--init-cross-scale-from", type=Path,
                        help="Initialize new scale links from a compatible checkpoint with no scale links.")
    parser.add_argument("--learning-rate", type=float,
                        help="Adam learning rate. Defaults to 1e-4 for cross-scale initialization and 1e-3 otherwise.")
    parser.add_argument("--split-heads", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--isolation-weight", type=float, default=0.05,
                        help="Penalty for pressure spikes unsupported by the reference contact mask.")
    parser.add_argument("--j2-sampling", choices=("pressure", "fixed"), default="pressure")
    parser.add_argument("--green-kernel", choices=GREEN_KERNELS, default="matlab",
                        help="Green kernel for new training. Prediction and refinement inherit the checkpoint convention.")
    parser.add_argument("--refine-pressure-from", type=Path,
                        help="Freeze a fitted model and train a full-resolution pressure correction.")
    parser.add_argument("--j2-weight", type=float, default=0.01)
    parser.add_argument("--j2-steps", type=int, default=32)
    parser.add_argument("--j2-depth", type=float, default=0.1,
                        help="Finite J2 depth in mm; choose below the plastic zone (bottom displacement is zero).")
    parser.add_argument("--j2-depth-points", type=int, default=8)
    parser.add_argument("--j2-patch-size", type=int, default=16,
                        help="Interior collocation width; J2 uses a larger window with a tapered far-field edge.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--input", type=Path, help="Prediction NPZ with h_equivalent, F, E1, E2, n1, n2, Q1 and T1.")
    parser.add_argument("--coarse-to-fine", action=argparse.BooleanOptionalAction,
                        help="Override automatic tiling when both input axes exceed the checkpoint grid.")
    args = parser.parse_args()
    if args.learning_rate is None:
        args.learning_rate = 1e-4 if args.init_cross_scale_from else 1e-3
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive.")
    supported_fusion = (args.operator != "fourier" and args.wavelet_tree == "single"
                        and args.wavelet_kernel == "spatial")
    if args.cross_scale_wavelet is None:
        args.cross_scale_wavelet = supported_fusion and args.operator == "wavelet"
    if args.cross_scale_wavelet and not supported_fusion:
        parser.error("--cross-scale-wavelet requires spatial single-tree wavelet blocks.")
    if args.init_cross_scale_from and (
            not args.cross_scale_wavelet or args.refine_pressure_from or args.input):
        parser.error("--init-cross-scale-from requires cross-scale training without pressure refinement.")
    if (args.checkpoint is None) != (args.input is None):
        parser.error("--checkpoint and --input must be supplied together.")
    if (args.size < 2 or args.warmup_epochs < 0 or args.epochs < 1
            or args.lbfgs_steps < 0 or args.batch_size < 1):
        parser.error("--size, --epochs and --batch-size must be positive; "
                     "--warmup-epochs and --lbfgs-steps must be nonnegative.")
    for value in (args.dx, args.dy):
        if value is not None and (not np.isfinite(value) or value <= 0):
            parser.error("--dx and --dy must be positive finite values in mm.")
    if (not all(np.isfinite(args.data_weights)) or min(args.data_weights) < 0
            or sum(args.data_weights) <= 0):
        parser.error("--data-weights must be finite and nonnegative, with at least one positive weight.")
    if not np.isfinite(args.isolation_weight) or args.isolation_weight < 0:
        parser.error("--isolation-weight must be finite and nonnegative.")
    if not np.isfinite(args.auxiliary_weight) or args.auxiliary_weight < 0:
        parser.error("--auxiliary-weight must be finite and nonnegative.")
    if not np.isfinite(args.fb_weight) or args.fb_weight < 0:
        parser.error("--fb-weight must be finite and nonnegative.")
    if (args.input is None and args.pressure_head == "softplus" and args.fb_weight > 0
            and not args.refine_pressure_from):
        parser.error("--pressure-head softplus cannot be combined with FB contact loss; "
                     "use --pressure-head simplex or set --fb-weight 0.")
    if (not np.isfinite(args.j2_weight) or args.j2_weight < 0 or args.j2_steps < 1
            or not np.isfinite(args.j2_depth) or args.j2_depth <= 0
            or args.j2_depth_points < 3 or args.j2_patch_size < 3):
        parser.error("Invalid J2 weight, load steps, integration depth or collocation grid.")
    if args.j2_weight and args.size < 3:
        parser.error("J2 collocation requires --size of at least 3.")
    if args.j2_weight and args.refine_pressure_from:
        parser.error("J2 training requires the joint model; pressure-only refinement needs --j2-weight 0.")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    if args.input:
        args.output = args.output or ROOT / "runs" / "terminal" / "prediction.npz"
        predict(args)
    else:
        if args.refine_pressure_from:
            filename = "pressure_refined.pt"
        elif args.operator == "fourier":
            filename = "operator_fourier.pt"
        else:
            filename = f"operator_{args.operator}_{args.wavelet_tree}.pt"
        if not args.refine_pressure_from and args.operator != "fourier" and args.wavelet_kernel == "spatial":
            filename = f"{Path(filename).stem}_spatial.pt"
        if not args.refine_pressure_from and args.split_heads:
            filename = f"{Path(filename).stem}_split.pt"
        if not args.refine_pressure_from and args.cross_scale_wavelet:
            filename = f"{Path(filename).stem}_cross_scale.pt"
        if not args.refine_pressure_from and args.green_kernel == "mirror":
            filename = f"{Path(filename).stem}_mirror.pt"
        args.output = args.output or ROOT / "runs" / "terminal" / filename
        if args.refine_pressure_from and args.output.resolve() == args.refine_pressure_from.resolve():
            parser.error("Pressure refinement output must differ from the source checkpoint.")
        if args.init_cross_scale_from and args.output.resolve() == args.init_cross_scale_from.resolve():
            parser.error("Cross-scale output must differ from the initialization checkpoint.")
        train(args)


if __name__ == "__main__":
    main()
