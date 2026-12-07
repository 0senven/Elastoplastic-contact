"""Differentiable two-dimensional db4 with half-sample symmetric extension."""

import torch
from torch import nn
from torch.nn import functional as F


class Db4Transform2D(nn.Module):
    level = 3

    def __init__(self):
        super().__init__()
        low = torch.tensor([
            0.2303778133088965, 0.7148465705529154,
            0.6308807679298587, -0.027983769416859854,
            -0.18703481171909309, 0.030841381835560764,
            0.0328830116668852, -0.010597401785069032,
        ], dtype=torch.float64)
        high = low.flip(0) * low.new_tensor((1, -1) * 4)
        filters = torch.stack([torch.outer(y, x) for y in (low, high) for x in (low, high)])
        self.register_buffer("filters", filters[:, None], persistent=False)

    @staticmethod
    def _symmetric_indices(length, device):
        # The first db4 analysis window starts six samples before the grid.
        indices = torch.arange(-6, length + 6 + length % 2, device=device)
        wrapped = indices.remainder(2 * length)
        return torch.minimum(wrapped, 2 * length - 1 - wrapped)

    def split(self, x):
        batch, channels, ny, nx = x.shape
        padded = x.index_select(-2, self._symmetric_indices(ny, x.device))
        padded = padded.index_select(-1, self._symmetric_indices(nx, x.device))
        bands = F.conv2d(padded.flatten(0, 1)[:, None], self.filters.to(x), stride=2)
        return bands.unflatten(0, (batch, channels))

    def merge(self, bands, shape):
        batch, channels = bands.shape[:2]
        ny, nx = shape
        # One band reconstructs only the low-pass component. Four reconstruct all bands.
        filters = self.filters[:bands.shape[2]].to(bands)
        reconstructed = F.conv_transpose2d(bands.flatten(0, 1), filters, stride=2)
        return reconstructed[:, 0, 6:6 + ny, 6:6 + nx].unflatten(0, (batch, channels))

    def pyramid(self, x):
        details = []
        for _ in range(self.level):
            shape = x.shape[-2:]
            bands = self.split(x)
            x = bands[:, :, 0]
            details.append((bands[:, :, 1:], shape))
        return x, details


class AdjacentScaleFusion(nn.Module):
    """Exchange aligned coefficient features in both directions."""

    def __init__(self, width, coarse_bands):
        super().__init__()
        fine_channels = 3 * width
        coarse_channels = coarse_bands * width
        self.to_coarse = nn.Conv2d(fine_channels, coarse_channels, 1, bias=False)
        self.to_fine = nn.Conv2d(coarse_channels, fine_channels, 1, bias=False)
        nn.init.zeros_(self.to_coarse.weight)
        nn.init.zeros_(self.to_fine.weight)

    def forward(self, fine, coarse, transform):
        fine_channels = fine.flatten(1, 2)
        coarse_channels = coarse.flatten(1, 2)
        # Use the same analysis/synthesis lattice as the pyramid, including odd grids.
        reduced = transform.split(fine_channels)[:, :, 0] * .5
        projected = self.to_fine(coarse_channels)
        expanded = transform.merge(projected.unsqueeze(2), fine.shape[-2:]) * 2.
        return expanded.unflatten(1, fine.shape[1:3]), self.to_coarse(reduced).unflatten(1, coarse.shape[1:3])


class WaveletIntegral2D(nn.Module):
    """Subband spatial convolution followed by trainable channel mixing."""

    def __init__(self, width, tree="single", *, spatial=True, cross_scale=False):
        super().__init__()
        if tree not in ("single", "full"):
            raise ValueError(f"Unsupported wavelet tree: {tree}")
        if cross_scale and (tree != "single" or not spatial):
            raise ValueError("Cross-scale fusion requires the spatial single-tree kernel.")
        self.tree = tree
        self.transform = Db4Transform2D()
        level = self.transform.level
        count = 1 + 3 * level if tree == "single" else 4 ** level
        self.weight = nn.Parameter(torch.randn(count, width, width) * .02)
        if spatial:
            self.spatial_weight = nn.Parameter(torch.randn(count, width, 3, 3) * .02)
        else:
            self.register_parameter("spatial_weight", None)
        if cross_scale:
            self.scale_links = nn.ModuleList(
                AdjacentScaleFusion(width, coarse_bands=4 if index == level - 2 else 3)
                for index in range(level - 1)
            )

    def _fuse_scales(self, levels):
        fused = list(levels)
        for index, link in enumerate(self.scale_links):
            fine_update, coarse_update = link(levels[index], levels[index + 1], self.transform)
            fused[index] = fused[index] + fine_update
            fused[index + 1] = fused[index + 1] + coarse_update
        return fused

    def _multiply(self, bands, indices, dilation):
        if self.spatial_weight is not None:
            batch, width, count, ny, nx = bands.shape
            x = bands.transpose(1, 2).reshape(batch, count * width, ny, nx)
            kernel = self.spatial_weight[indices].reshape(count * width, 1, 3, 3)
            x = F.pad(x, (dilation,) * 4, mode="replicate")
            mixed = F.conv2d(x, kernel, dilation=dilation, groups=count * width)
            bands = bands + mixed.reshape(batch, count, width, ny, nx).transpose(1, 2)
        return torch.einsum("bishw,sio->boshw", bands, self.weight[indices])

    def forward(self, x):
        if self.tree == "full":
            return self._packet(x)
        low, details = self.transform.pyramid(x)
        levels = []
        for level, (detail, _) in enumerate(details, start=1):
            start = 1 + 3 * (level - 1)
            levels.append(self._multiply(detail, slice(start, start + 3), level))
        low = self._multiply(low.unsqueeze(2), slice(1), self.transform.level)
        levels[-1] = torch.cat((low, levels[-1]), dim=2)
        if hasattr(self, "scale_links"):
            levels = self._fuse_scales(levels)
        _, shape = details[-1]
        reconstructed = self.transform.merge(levels[-1], shape)
        for high, (_, shape) in zip(reversed(levels[:-1]), reversed(details[:-1])):
            reconstructed = self.transform.merge(torch.cat((reconstructed.unsqueeze(2), high), dim=2), shape)
        return reconstructed

    def _packet(self, x):
        width = x.shape[1]
        shapes = []
        for _ in range(self.transform.level):
            shapes.append(x.shape[-2:])
            x = self.transform.split(x).flatten(1, 2)
        x = self._multiply(x.unflatten(1, (width, -1)), slice(None), self.transform.level).flatten(1, 2)
        for shape in reversed(shapes):
            x = self.transform.merge(x.unflatten(1, (-1, 4)), shape)
        return x
