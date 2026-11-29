"""An in-memory microscope that answers the Pycro-Manager ``Core`` API.

:class:`DemoCore` is what the server hands to ``PycromanagerHardware`` when it is
started with ``--demo``. It implements the subset of MMCore that
``microscope_control`` and this server call -- device properties, an XY stage and
a focus stage with simulated travel time, two cameras that snap and stream, a
circular buffer, ROI, config groups -- and nothing more. Unknown devices and
properties raise, the way MMCore does, so a typo in a config fails here too.

Both cameras look at one :class:`VirtualSlide`: a procedurally generated
H&E-like section built from what real tissue has -- islands of tissue holding
fibrous stroma, glands, fat and lymphoid follicles, wavy collagen fibres with
spindle nuclei along them, and winding vessels full of red cells -- so every
field looks different and the direction of a move can be read from the image.
It lies on a tilted, gently undulating focal surface within about +/-22 um of
Z = 0. Moving the stage pans across it; moving Z defocuses it, so autofocus
sweeps produce a real focus curve with a single peak. The slide pattern is
seeded, so the same stage position always shows the same field, up to
per-frame noise.

Three ways of looking at it:

* ``DCam``, an 8-bit colour camera on the transmitted lamp ``DLamp``: brightfield.
* ``DMonoCam``, a 12-bit monochrome camera, behind a liquid-crystal universal
  compensator (``MeadowlarkLC``) and a circular analyser on the transmitted
  path -- an LC-PolScope -- and on an epi port lit by a four-line LED
  (``DLED``, 385/475/550/621 nm) for fluorescence. The specimen carries a
  birefringence map (collagen with its slow axis along each fibre, vessel
  walls, isotropic nuclei and lumens) and four fluorophore
  maps (nuclei, weak autofluorescence, eosin, sparse puncta) laid over the
  same tissue, so every modality shows the same place.

The polarization optics follow ``polscope_library.calibration``'s forward model
(polarizer at 0 deg, LC-A at 45 deg, LC-B at 0 deg, specimen, circular analyser),
so the five states reconstruct to the planted retardance and orientation with
either of that library's methods. The instrument adds what a real one has: a
small field-fixed residual retardance (about 0.6 to 2.7 nm), a liquid crystal
that lands a few hundredths of a wave from what it is told, depolarization that
limits the extinction ratio to about 265, and an adapter wavelength that scales
every retardance when it differs from the 549 nm the lamp delivers. A measured
background removes the first; calibration finds the second.

Device labels follow Micro-Manager's Demo adapter where it has an obvious
counterpart (``DCam``, ``DStage``); ``MeadowlarkLC`` and its property names are
the Meadowlark adapter's; ``XYStage``, ``DLamp``, ``DMonoCam`` and ``DLED`` are
this core's own labels. Running the demo config against a real Micro-Manager
Demo configuration has not been tried.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Java-shaped return values
# --------------------------------------------------------------------------- #


class StrVector(list):
    """A list that also answers ``size()`` / ``get(i)`` like MMCore's StrVector.

    Callers in this code base reach the Java bindings both ways -- ``list(vec)``
    and ``vec.get(i) for i in range(vec.size())`` -- so this satisfies both.
    """

    def size(self) -> int:
        return len(self)

    def get(self, i: int):
        return self[i]


class TaggedImage:
    """The ``.pix`` / ``.tags`` pair that ``core.get_tagged_image()`` returns."""

    def __init__(self, pix: np.ndarray, tags: Dict[str, object]):
        self.pix = pix
        self.tags = tags


# --------------------------------------------------------------------------- #
# The specimen
# --------------------------------------------------------------------------- #


def _smoothstep(edge0: float, edge1, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _lattice_hash(ix: np.ndarray, iy: np.ndarray, seed: float) -> np.ndarray:
    """Deterministic pseudo-random value in [0, 1) at integer lattice points."""
    v = np.sin(ix * 12.9898 + iy * 78.233 + seed * 0.7311) * 43758.5453
    return v - np.floor(v)


def _value_noise(
    x: np.ndarray, y: np.ndarray, cell: float, seed: float, quintic: bool = False
) -> np.ndarray:
    """Bilinearly interpolated lattice noise with ``cell`` spacing, in [0, 1).

    ``quintic`` smooths the interpolant to second order, so the noise's
    gradient has no kinks along the lattice lines (needed where the gradient
    itself is drawn, as the collagen fibres' direction is).
    """
    gx = np.floor(x / cell)
    gy = np.floor(y / cell)
    fx = x / cell - gx
    fy = y / cell - gy
    # Smooth the interpolant so cell edges do not show.
    if quintic:
        ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
        uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    else:
        ux = fx * fx * (3.0 - 2.0 * fx)
        uy = fy * fy * (3.0 - 2.0 * fy)
    a = _lattice_hash(gx, gy, seed)
    b = _lattice_hash(gx + 1.0, gy, seed)
    c = _lattice_hash(gx, gy + 1.0, seed)
    d = _lattice_hash(gx + 1.0, gy + 1.0, seed)
    top = a + (b - a) * ux
    bottom = c + (d - c) * ux
    return top + (bottom - top) * uy


def _fractal_noise(
    x: np.ndarray, y: np.ndarray, cell: float, seed: float, octaves: int, quintic: bool = False
) -> np.ndarray:
    """Sum of ``octaves`` value-noise layers, each half the cell and half the weight."""
    total = np.zeros_like(x)
    weight = 1.0
    norm = 0.0
    for i in range(octaves):
        total += weight * _value_noise(x, y, cell, seed + 17.0 * i, quintic)
        norm += weight
        cell *= 0.5
        weight *= 0.5
    return total / norm


_M32 = 0xFFFFFFFF


def _int_hash(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    """Pseudo-random value in [0, 1) per integer lattice point (multiply-xorshift)."""
    h = (
        np.asarray(ix, dtype=np.int64) * 374761393
        + np.asarray(iy, dtype=np.int64) * 668265263
        + seed * 2246822519
    ) & _M32
    h = ((h ^ (h >> 15)) * 2246822519) & _M32
    h = ((h ^ (h >> 13)) * 3266489917) & _M32
    h ^= h >> 16
    return h * (1.0 / 4294967296.0)


def _coarse_axis(n: int, step: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every ``step``-th index of ``n`` (and the last), and for each of the ``n``
    indices the coarse sample to its left and the weight of the one to its right."""
    idx = np.unique(np.r_[np.arange(0, n, step), n - 1])
    if len(idx) == 1:
        return idx, np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.float32)
    i = np.arange(n)
    j = np.clip(np.searchsorted(idx, i, side="right") - 1, 0, len(idx) - 2)
    t = ((i - idx[j]) / (idx[j + 1] - idx[j])).astype(np.float32)
    return idx, j, t


def _upsample(coarse: np.ndarray, cols, rows) -> np.ndarray:
    """Bilinear interpolation of ``coarse[..., r, c]`` back to the full grid."""
    (cj, ct), (rj, rt) = cols, rows
    if coarse.shape[-1] > 1:
        coarse = (
            coarse[..., cj] * (1.0 - ct)
            + coarse[..., np.minimum(cj + 1, coarse.shape[-1] - 1)] * ct
        )
    else:
        coarse = coarse[..., cj]
    if coarse.shape[-2] > 1:
        lo = coarse[..., rj, :]
        hi = coarse[..., np.minimum(rj + 1, coarse.shape[-2] - 1), :]
        return lo * (1.0 - rt[:, None]) + hi * rt[:, None]
    return coarse[..., rj, :]


class _Cells:
    """The nearest of one jittered feature point per ``cell``-sized square, per pixel.

    ``d1`` is the distance to the nearest point and, with ``second``, ``d2`` to
    the second-nearest; with ``offsets``, ``dx``/``dy`` is the offset from the
    nearest. :meth:`attr` gives each point's own random number for a seed, so a
    feature keeps its size, shape and colour wherever it is seen from. With
    ``stretch`` = (angle, ratio) (per pixel or scalar), distance is measured in a
    frame turned by the angle and squeezed across it, which makes the features
    ellipses elongated along the angle. The points are hashed once per cell into
    a small table and looked up, not re-hashed per pixel. Works on any shape of
    ``x``/``y``, including the 1-D pixel lists of a mask.
    """

    def __init__(self, x, y, cell, seed, jitter=0.9, stretch=None, second=False, offsets=False):
        gx = np.floor(x / cell).astype(np.int64)
        gy = np.floor(y / cell).astype(np.int64)
        self._k = np.zeros(x.shape, dtype=np.int64)
        self.d1 = np.full(x.shape, np.inf, dtype=np.float32)
        self.d2 = np.full(x.shape, np.inf, dtype=np.float32) if second else None
        self.dx = np.zeros(x.shape, dtype=np.float32) if offsets else None
        self.dy = np.zeros(x.shape, dtype=np.float32) if offsets else None
        if x.size == 0:
            self._tx = self._ty = np.zeros((1, 1), dtype=np.int64)
            return
        gx0, gy0 = int(gx.min()) - 1, int(gy.min()) - 1
        nx, ny = int(gx.max()) + 2 - gx0, int(gy.max()) + 2 - gy0
        self._tx, self._ty = np.meshgrid(np.arange(gx0, gx0 + nx), np.arange(gy0, gy0 + ny))
        # Positions relative to the table's corner, so float32 keeps sub-um precision.
        ox0, oy0 = gx0 * cell, gy0 * cell
        jx = _int_hash(self._tx, self._ty, seed) - 0.5
        jy = _int_hash(self._tx, self._ty, seed + 1) - 0.5
        px = ((self._tx - gx0 + 0.5 + jitter * jx) * cell).astype(np.float32).ravel()
        py = ((self._ty - gy0 + 0.5 + jitter * jy) * cell).astype(np.float32).ravel()
        lx = (x - ox0).astype(np.float32)
        ly = (y - oy0).astype(np.float32)
        if stretch is not None:
            cos_a = np.cos(stretch[0]).astype(np.float32)
            sin_a = np.sin(stretch[0]).astype(np.float32)
            ratio = np.float32(stretch[1])
        base = (gy - gy0) * nx + (gx - gx0)
        d1sq = np.full(x.shape, np.inf, dtype=np.float32)
        d2sq = np.full(x.shape, np.inf, dtype=np.float32) if second else None
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                k = base + (oy * nx + ox)
                dx = lx - np.take(px, k)
                dy = ly - np.take(py, k)
                if stretch is None:
                    dsq = dx * dx + dy * dy
                else:
                    u = (dx * cos_a + dy * sin_a) / ratio
                    v = (dy * cos_a - dx * sin_a) * ratio
                    dsq = u * u + v * v
                closer = dsq < d1sq
                if second:
                    np.minimum(d2sq, np.where(closer, d1sq, dsq), out=d2sq)
                np.copyto(d1sq, dsq, where=closer)
                np.copyto(self._k, k, where=closer)
                if offsets:
                    np.copyto(self.dx, dx, where=closer)
                    np.copyto(self.dy, dy, where=closer)
        self.d1 = np.sqrt(d1sq)
        if second:
            self.d2 = np.sqrt(d2sq)

    def attr(self, seed: int) -> np.ndarray:
        return np.take(_int_hash(self._tx, self._ty, seed).ravel().astype(np.float32), self._k)


def _disc(d: np.ndarray, radius, soft: float = 0.6) -> np.ndarray:
    """1 inside ``radius``, 0 outside, with a ``soft`` um edge."""
    return 1.0 - _smoothstep(radius - soft, radius + soft, d)


#: H&E colours of what the section is made of, RGB 0-255 as the colour camera sees it.
_GLASS = np.array([243.0, 241.0, 246.0])
_LOOSE_STROMA = np.array([232.0, 180.0, 207.0])
_COLLAGEN = np.array([214.0, 122.0, 168.0])
_CYTOPLASM = np.array([206.0, 152.0, 198.0])
_SECRETION = np.array([234.0, 178.0, 206.0])
_PLASMA = np.array([238.0, 206.0, 220.0])
_MUSCLE = np.array([216.0, 112.0, 156.0])
_RED_CELL = np.array([204.0, 50.0, 66.0])
_MEMBRANE = np.array([224.0, 156.0, 192.0])
_NUCLEUS = np.array([82.0, 48.0, 126.0])
_LYMPHOCYTE = np.array([60.0, 34.0, 104.0])


@dataclass
class VirtualSlide:
    """A procedural H&E-like section and the focal surface it lies on.

    The slide covers ``[-half_x, half_x] x [-half_y, half_y]`` micrometres with
    the stage origin at its centre; beyond that the camera sees bare glass.

    The section is built like real tissue, so that every field looks different
    and a field's neighbours can be told apart: islands of tissue a few
    millimetres across, each a patchwork of regions (fibrous stroma, glandular
    epithelium, fat, round lymphoid follicles); wavy collagen fibres whose
    direction drifts across the section, with spindle-shaped nuclei lying along
    them; oval glands of different sizes with a lumen and a ring of columnar
    nuclei; and winding blood vessels, packed with red cells, that run for
    millimetres. Every feature is placed by a hash of where it is, so the same
    stage position always shows the same thing.
    """

    seed: float = 7.0
    half_x_um: float = 20000.0
    half_y_um: float = 10000.0
    # Focal surface: a tilt of ``tilt_um_per_mm`` plus a slow wobble, so Z
    # differs across the slide the way a real section does.
    tilt_um_per_mm: float = 0.6
    wobble_um: float = 8.0
    # Defocus blur in pixels per micrometre away from the focal surface.
    blur_px_per_um: float = 0.35
    # Illumination that renders the glass as full white.
    reference_exposure_ms: float = 10.0
    reference_intensity: float = 25.0

    def focus_z(self, x_um: float, y_um: float) -> float:
        """Z of best focus at a stage position, in micrometres."""
        tilt = self.tilt_um_per_mm * (0.001 * x_um) + 0.5 * self.tilt_um_per_mm * (0.001 * y_um)
        wobble = self.wobble_um * (
            math.sin(x_um / 3700.0 + self.seed) * math.cos(y_um / 2900.0 - self.seed)
        )
        return tilt + wobble

    def tissue_fraction(self, x_um: float, y_um: float, fov_um: float) -> float:
        """Rough fraction of a field at (x, y) covered by tissue; used by tests."""
        n = 32
        xs = np.linspace(x_um - fov_um / 2, x_um + fov_um / 2, n)
        ys = np.linspace(y_um - fov_um / 2, y_um + fov_um / 2, n)
        gx, gy = np.meshgrid(xs, ys)
        return float(self._tissue_mask(gx, gy).mean())

    def _tissue_mask(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        islands = _fractal_noise(x, y, 2500.0, self.seed, 3)
        # A crisp, slightly ragged edge, as a cut section has.
        ragged = _fractal_noise(x, y, 120.0, self.seed + 9.0, 2) - 0.5
        mask = _smoothstep(0.5095, 0.5125, islands + 0.012 * ragged)
        on_slide = (np.abs(x) < self.half_x_um) & (np.abs(y) < self.half_y_um)
        return mask * on_slide

    def _axes(
        self, x_um: float, y_um: float, width_px: int, height_px: int, pixel_size_um: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Stage X of every column and Y of every row of a field centred on (x, y)."""
        cols = (np.arange(width_px, dtype=np.float64) - width_px / 2.0 + 0.5) * pixel_size_um
        rows = (np.arange(height_px, dtype=np.float64) - height_px / 2.0 + 0.5) * pixel_size_um
        return x_um + cols, y_um + rows

    def _layer_seed(self, k: int) -> int:
        return int(self.seed * 1000.0) + 101 * k

    def _slow_fields(self, x: np.ndarray, y: np.ndarray) -> Dict[str, np.ndarray]:
        """Everything that varies over tens of micrometres or more.

        ``psi`` is the collagen "stream function": fibres run along its contour
        lines, so they curve, bunch and fan out without ever crossing, and the
        fibre direction is known exactly (for the birefringence). Vessels run
        along one contour of ``vessel``; ``psi_x`` etc. are gradients, in 1/um.
        """
        s = self._layer_seed
        f: Dict[str, np.ndarray] = {}
        f["tissue"] = self._tissue_mask(x, y)
        f["zone_gland"] = _fractal_noise(x, y, 1600.0, s(1), 3)
        f["zone_fat"] = _fractal_noise(x, y, 1300.0, s(2), 3)
        follicles = _Cells(x, y, 1400.0, s(3), jitter=0.5)
        radius = 140.0 + 200.0 * follicles.attr(s(4))
        f["follicle"] = _disc(follicles.d1, radius, 25.0) * (follicles.attr(s(5)) < 0.2)
        e = 0.5
        for name, cell, k, octaves in (
            ("psi", 700.0, 6, 3),
            ("vessel", 1500.0, 7, 3),
            ("capillary", 320.0, 8, 2),
        ):
            v = _fractal_noise(x, y, cell, s(k), octaves, quintic=True)
            f[name] = v
            f[name + "_x"] = (_fractal_noise(x + e, y, cell, s(k), octaves, True) - v) / e
            f[name + "_y"] = (_fractal_noise(x, y + e, cell, s(k), octaves, True) - v) / e
        f["bundles"] = _fractal_noise(x, y, 150.0, s(9), 2)
        f["vessel_width"] = _value_noise(x, y, 900.0, s(10))
        f["capillary_on"] = _value_noise(x, y, 260.0, s(11))
        f["crimp"] = _value_noise(x, y, 120.0, s(12))
        f["warp_x"] = _fractal_noise(x, y, 60.0, s(13), 2) - 0.5
        f["warp_y"] = _fractal_noise(x, y, 60.0, s(14), 2) - 0.5
        f["blood"] = _value_noise(x, y, 80.0, s(15))
        f["grain"] = _fractal_noise(x, y, 14.0, s(16), 2)
        return f

    def _glands(self, xs: np.ndarray, ys: np.ndarray, zone_gland) -> Dict[str, np.ndarray]:
        """Glands: an oval of epithelium around a lumen, columnar nuclei at its base.

        One candidate per 210 um square, kept with a probability that rises with
        the glandular region's strength at its centre (so a gland is never cut
        by a region boundary), and drawn only inside its own bounding box.
        Shape, size, turn, lobes, lumen and secretion come from the square's
        hash, so each gland is recognisable when it comes back into view.
        """
        s = self._layer_seed
        shape = (len(ys), len(xs))
        out = {
            k: np.zeros(shape, dtype=np.float32) for k in ("gland", "lumen", "nuclei", "secretion")
        }
        cell, reach = 210.0, 75.0
        gx = np.arange(math.floor((xs[0] - reach) / cell), math.floor((xs[-1] + reach) / cell) + 1)
        gy = np.arange(math.floor((ys[0] - reach) / cell), math.floor((ys[-1] + reach) / cell) + 1)
        tx, ty = np.meshgrid(gx, gy)
        tx, ty = tx.ravel(), ty.ravel()
        cx = (tx + 0.5 + 0.3 * (_int_hash(tx, ty, s(23)) - 0.5)) * cell
        cy = (ty + 0.5 + 0.3 * (_int_hash(tx, ty, s(23) + 1) - 0.5)) * cell
        zone = _smoothstep(0.50, 0.56, zone_gland(cx, cy))
        keep = _int_hash(tx, ty, s(24)) < 0.06 + 0.8 * zone
        rand = [_int_hash(tx, ty, s(25 + i)) for i in range(7)]
        for i in np.flatnonzero(keep):
            a = 26.0 + 30.0 * rand[0][i]
            b = a * (0.5 + 0.45 * rand[1][i])
            turn = math.pi * rand[2][i]
            c0 = np.searchsorted(xs, cx[i] - 1.25 * a)
            c1 = np.searchsorted(xs, cx[i] + 1.25 * a)
            r0 = np.searchsorted(ys, cy[i] - 1.25 * a)
            r1 = np.searchsorted(ys, cy[i] + 1.25 * a)
            if c0 >= c1 or r0 >= r1:
                continue
            dx, dy = np.meshgrid(xs[c0:c1] - cx[i], ys[r0:r1] - cy[i])
            u = dx * math.cos(turn) + dy * math.sin(turn)
            v = dy * math.cos(turn) - dx * math.sin(turn)
            phi = np.arctan2(v / b, u / a)
            wobble = (
                1.0
                + 0.11 * np.sin(3.0 * phi + 6.283 * rand[3][i])
                + 0.07 * np.sin(5.0 * phi + 6.283 * rand[4][i])
            )
            rho = np.hypot(u / a, v / b) / wobble
            lumen_r = 0.42 + 0.22 * rand[5][i]
            gland = _disc(rho, 1.0, 0.03)
            lumen = _disc(rho, lumen_r, 0.03)
            n_cells = max(10.0, round(math.pi * (a + b) / 5.5))
            columns = _smoothstep(0.45, 0.8, 0.5 + 0.5 * np.cos(n_cells * phi))
            band = _smoothstep(lumen_r + 0.12, lumen_r + 0.2, rho) * _disc(rho, 0.9, 0.04)
            win = (slice(r0, r1), slice(c0, c1))
            np.maximum(out["gland"][win], gland, out=out["gland"][win])
            np.maximum(out["lumen"][win], lumen, out=out["lumen"][win])
            np.maximum(out["nuclei"][win], columns * band * gland, out=out["nuclei"][win])
            if rand[6][i] < 0.3:
                np.maximum(out["secretion"][win], lumen, out=out["secretion"][win])
        return out

    def _structure(self, xs: np.ndarray, ys: np.ndarray) -> Dict[str, np.ndarray]:
        """What every rendering is made of, per pixel of the grid ``xs`` x ``ys``.

        Each map is 0 to 1: ``tissue``; the H&E parts (``collagen``, ``loose``
        stroma, gland ``cytoplasm``, ``lumen``, ``secretion``, vessel ``plasma``
        and ``muscle``, ``red_cells``, fat ``membrane`` and cell interior ``fat``, ``nuclei`` and
        ``lymphocytes``); ``eosin`` (stain density); ``fibre_angle`` (radians,
        the direction of the collagen or muscle fibres at each pixel).
        """
        s = self._layer_seed
        px = abs(xs[1] - xs[0]) if len(xs) > 1 else (abs(ys[1] - ys[0]) if len(ys) > 1 else 1.0)
        # The slow fields on a coarse grid (no coarser than 4 um), interpolated.
        step = int(min(8, max(1, 4.0 / px)))
        ci, cj, ct = _coarse_axis(len(xs), step)
        ri, rj, rt = _coarse_axis(len(ys), step)
        cx, cy = np.meshgrid(xs[ci], ys[ri])
        slow = self._slow_fields(cx, cy)
        stacked = _upsample(np.stack(list(slow.values())).astype(np.float32), (cj, ct), (rj, rt))
        f = dict(zip(slow.keys(), stacked))
        x, y = np.meshgrid(xs, ys)
        tissue = np.clip(f["tissue"], 0.0, 1.0)

        # Regions: follicles sit in the stroma; fat and glands take turns.
        follicle = np.clip(f["follicle"], 0.0, 1.0)
        gland_zone = _smoothstep(0.50, 0.56, f["zone_gland"]) * (1.0 - follicle)
        fat_edge = f["zone_fat"] + 0.02 * f["warp_x"]
        # Fat lobules have a sharp edge; glandular regions win where both apply.
        fat_zone = (
            _smoothstep(0.619, 0.621, fat_edge)
            * (1.0 - _smoothstep(0.525, 0.535, f["zone_gland"]))
            * (1.0 - follicle)
        )

        # Collagen: dashes along the contours of psi, typically 5 to 13 um apart, gently
        # crimped. Where psi is nearly flat the direction is undefined (a whorl's
        # centre), so the fibres fade out there instead of fanning into a star.
        g = np.hypot(f["psi_x"], f["psi_y"]) + np.float32(1e-9)
        fibre_angle = np.arctan2(f["psi_y"], f["psi_x"]) + np.float32(0.5 * np.pi)
        along = (x * np.cos(fibre_angle) + y * np.sin(fibre_angle)).astype(np.float32)
        phase = f["psi"] * 195.0 + 0.08 * np.sin(along / 7.0 + 6.283 * f["crimp"])
        fibre_id = np.floor(phase)
        dash = _int_hash(fibre_id, np.floor(along / 30.0), s(20))
        width = 0.16 + 0.12 * _int_hash(fibre_id, np.zeros_like(fibre_id), s(19))
        profile = 1.0 - _smoothstep(width - 0.08, width + 0.06, np.abs(phase - fibre_id - 0.5))
        spacing_px = 1.0 / (195.0 * g * px)
        resolved = _smoothstep(2.5, 4.0, spacing_px)  # finer than that shows as its mean
        bundle = _smoothstep(0.26, 0.46, f["bundles"]) * _smoothstep(2.5e-4, 5e-4, g)
        collagen = bundle * (resolved * profile * (dash < 0.75) + (1.0 - resolved) * 0.3)

        # Vessels: a contour of a slow field, 6 to 22 um across; capillaries.
        vg = np.maximum(np.hypot(f["vessel_x"], f["vessel_y"]), 2e-4)
        vdist = np.abs(f["vessel"] - 0.5) / vg
        vradius = 3.0 + 8.0 * f["vessel_width"]
        lumen_v = _disc(vdist, vradius)
        wall_v = np.clip(_disc(vdist, vradius + 2.0 + 0.4 * vradius) - lumen_v, 0.0, 1.0)
        cg = np.maximum(np.hypot(f["capillary_x"], f["capillary_y"]), 8e-4)
        capillary = _disc(np.abs(f["capillary"] - 0.5) / cg, 2.5) * _smoothstep(
            0.55, 0.62, f["capillary_on"]
        )
        vessel_lumen = np.maximum(lumen_v, capillary)
        vessel_angle = np.arctan2(f["vessel_y"], f["vessel_x"]) + np.float32(0.5 * np.pi)
        red_cells = np.zeros_like(tissue)
        red_centre = np.zeros_like(tissue)
        m = vessel_lumen > 0.01
        if m.any():
            red = _Cells(x[m], y[m], 6.0, s(21), jitter=0.8)
            red_cells[m] = (
                _disc(red.d1, 2.8, 0.5)
                * (red.attr(s(22)) < 0.55 + 0.4 * f["blood"][m])
                * vessel_lumen[m]
            )
            red_centre[m] = _disc(red.d1, 1.1, 0.6) * red_cells[m]

        gl = self._glands(xs, ys, lambda gx, gy: _fractal_noise(gx, gy, 1600.0, s(1), 3))
        gland, gland_lumen = gl["gland"], gl["lumen"]

        # Fat: polygonal cells tens of um across, thin pink membranes.
        membrane = np.zeros_like(tissue)
        m = fat_zone > 0.01
        if m.any():
            fat = _Cells(
                x[m] + 10.0 * f["warp_x"][m],
                y[m] + 10.0 * f["warp_y"][m],
                65.0,
                s(32),
                jitter=0.85,
                second=True,
            )
            membrane[m] = (1.0 - _smoothstep(0.7, 1.8, fat.d2 - fat.d1)) * fat_zone[m]
        fat_space = fat_zone - membrane

        # Nuclei: spindles along the fibres in stroma (and along vessel walls).
        in_wall = _smoothstep(0.2, 0.5, wall_v)
        fibre_angle = np.where(in_wall > 0.5, vessel_angle, fibre_angle)
        stroma_share = (1.0 - gland) * (1.0 - vessel_lumen) * (1.0 - fat_zone)
        spindle_nuclei = np.zeros_like(tissue)
        m = stroma_share * tissue > 0.01
        if m.any():
            sp = _Cells(x[m], y[m], 14.0, s(33), jitter=0.9, stretch=(fibre_angle[m], 2.0))
            keep = 0.12 + 0.25 * gland_zone[m] + 0.12 * follicle[m] + 0.5 * in_wall[m]
            spindle_nuclei[m] = _disc(sp.d1, 2.2, 0.4) * (sp.attr(s(34)) < keep) * stroma_share[m]
        lymphocytes = np.zeros_like(tissue)
        m = follicle * tissue > 0.01
        if m.any():
            ly = _Cells(x[m], y[m], 7.0, s(35), jitter=0.75)
            lymphocytes[m] = (
                _disc(ly.d1, 2.4, 0.4)
                * (ly.attr(s(36)) < 0.9 * follicle[m])
                * (1.0 - vessel_lumen[m])
            )

        parts = {
            "tissue": tissue,
            "collagen": collagen * stroma_share * tissue,
            "loose": stroma_share * (1.0 - collagen) * tissue,
            # Uneven, granular staining: some of the loose stroma takes up more eosin.
            "mottle": stroma_share
            * (1.0 - collagen)
            * tissue
            * np.clip(
                0.7 * f["grain"] - 0.12 + 0.25 * _smoothstep(0.3, 0.8, f["bundles"]), 0.0, 0.6
            ),
            "cytoplasm": (gland - gland_lumen) * tissue,
            "lumen": gland_lumen * tissue,
            "secretion": gl["secretion"] * tissue,
            "plasma": vessel_lumen * (1.0 - gland) * tissue,
            "muscle": wall_v * (1.0 - gland) * (1.0 - fat_space) * tissue,
            "red_cells": red_cells * (1.0 - gland) * tissue,
            "red_centre": red_centre * (1.0 - gland) * tissue,
            "membrane": membrane * tissue,
            "fat": fat_space * tissue,
            "nuclei": np.maximum(spindle_nuclei, gl["nuclei"]) * tissue,
            "lymphocytes": lymphocytes * (1.0 - gland) * tissue,
            "fibre_angle": fibre_angle % np.float32(np.pi),
        }
        parts["eosin"] = np.clip(
            0.35 * parts["loose"]
            + 1.0 * parts["collagen"]
            + 0.5 * parts["cytoplasm"]
            + 0.4 * parts["secretion"]
            + 0.25 * parts["plasma"]
            + 0.85 * parts["muscle"]
            + 1.0 * parts["red_cells"]
            + 0.6 * parts["membrane"],
            0.0,
            1.0,
        )
        return parts

    @staticmethod
    def _colour(parts: Dict[str, np.ndarray]) -> np.ndarray:
        """The H&E colour of a field, glass at about 243 of 255, as float RGB."""
        img = np.empty(parts["tissue"].shape + (3,), dtype=np.float32)
        img[...] = _GLASS

        def paint(weight: np.ndarray, colour: np.ndarray) -> None:
            # img = img * (1 - w) + colour * w, one channel at a time, in place.
            for c in range(3):
                ch = img[..., c]
                ch += (np.float32(colour[c]) - ch) * weight

        for name, colour in (
            ("loose", _LOOSE_STROMA),
            ("mottle", _COLLAGEN),
            ("collagen", _COLLAGEN),
            ("cytoplasm", _CYTOPLASM),
            ("secretion", _SECRETION),
            ("plasma", _PLASMA),
            ("muscle", _MUSCLE),
            ("membrane", _MEMBRANE),
            ("red_cells", _RED_CELL),
        ):
            paint(parts[name], colour)
        # Red cells are biconcave: paler in the middle.
        paint(0.35 * parts["red_centre"], _PLASMA)
        paint(parts["nuclei"], _NUCLEUS)
        paint(parts["lymphocytes"], _LYMPHOCYTE)
        return img

    def defocus_sigma_px(
        self, x_um: float, y_um: float, z_um: float, pixel_size_um: float
    ) -> float:
        """Gaussian blur, in pixels, of a field at (x, y) seen from focus z."""
        dz = abs(z_um - self.focus_z(x_um, y_um))
        return min(dz * self.blur_px_per_um / pixel_size_um * 0.65, 30.0)

    @staticmethod
    def _blur(img: np.ndarray, sigma_px: float) -> np.ndarray:
        if sigma_px <= 0.3:
            return img
        from scipy.ndimage import gaussian_filter

        if img.ndim == 3:
            out = np.empty_like(img)
            for c in range(img.shape[2]):
                out[..., c] = gaussian_filter(img[..., c], sigma_px, mode="nearest")
            return out
        return gaussian_filter(img, sigma_px, mode="nearest")

    def render(
        self,
        x_um: float,
        y_um: float,
        z_um: float,
        width_px: int,
        height_px: int,
        pixel_size_um: float,
        exposure_ms: float,
        intensity: float,
        lamp_on: bool,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Render the field centred on (x, y) at focus z as an RGB uint8 image."""
        xs, ys = self._axes(x_um, y_um, width_px, height_px, pixel_size_um)
        img = self._colour(self._structure(xs, ys))
        img = self._blur(img, self.defocus_sigma_px(x_um, y_um, z_um, pixel_size_um))

        if lamp_on:
            scale = (exposure_ms / self.reference_exposure_ms) * (
                intensity / self.reference_intensity
            )
        else:
            scale = 0.0
        img *= scale
        img += rng.normal(0.0, 2.0, img.shape)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    def overview(self, pixel_size_um: float = 20.0, supersample: int = 5) -> np.ndarray:
        """The whole slide in focus as an RGB uint8 image, for the Stage Map.

        Pixel ``(row, col)`` covers stage X from ``-half_x_um + col * pixel_size_um`` and stage Y
        from ``-half_y_um + row * pixel_size_um``, one ``pixel_size_um`` wide: columns run along
        +X and rows along +Y in stage coordinates, whatever the camera or stage polarity. Each
        pixel is the mean of ``supersample`` x ``supersample`` samples, so nuclei and fibres
        average into the local colour instead of aliasing. No defocus, noise or exposure: it is
        a map of the specimen, not a camera frame.
        """
        fine = pixel_size_um / supersample
        width = int(round(2 * self.half_x_um / pixel_size_um))
        height = int(round(2 * self.half_y_um / pixel_size_um))
        xs = -self.half_x_um + (np.arange(width * supersample) + 0.5) * fine
        out = np.empty((height, width, 3), dtype=np.uint8)
        rows_per_strip = 25
        for r0 in range(0, height, rows_per_strip):
            r1 = min(height, r0 + rows_per_strip)
            ys = -self.half_y_um + (np.arange(r0 * supersample, r1 * supersample) + 0.5) * fine
            rgb = self._colour(self._structure(xs, ys))
            rgb = rgb.reshape(r1 - r0, supersample, width, supersample, 3).mean(axis=(1, 3))
            out[r0:r1] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
        return out

    def specimen_maps(
        self, x_um: float, y_um: float, width_px: int, height_px: int, pixel_size_um: float
    ) -> Dict[str, np.ndarray]:
        """What the monochrome camera's modalities see, in focus, for a field.

        ``transmittance`` is the H&E section's transmission at 549 nm (the green
        channel, glass = 1). ``retardance_nm`` and ``orientation_rad`` are the
        birefringence: collagen fibres at up to 18 nm with the slow axis along
        each fibre, vessel walls (smooth muscle) at about 6 nm along the vessel,
        loose stroma and fat membranes at 1 to 2 nm, isotropic nuclei, lumens and
        glass. ``fl385`` ... ``fl621`` are fluorophore densities (0 to 1) excited
        by each LED line: nuclei (a DAPI stand-in), weak autofluorescence, eosin
        (which really does fluoresce in a TRITC set, brightest in collagen and
        red cells) and sparse puncta in a subset of the tissue (a Cy5 marker
        stand-in).
        """
        xs, ys = self._axes(x_um, y_um, width_px, height_px, pixel_size_um)
        parts = self._structure(xs, ys)
        tissue, eosin = parts["tissue"], parts["eosin"]
        nuclei = np.maximum(parts["nuclei"], parts["lymphocytes"])
        # Tissue that has cells in it: not a lumen, a vessel or a fat cell's interior.
        cellular = np.clip(tissue - parts["lumen"] - parts["plasma"] - parts["fat"], 0.0, 1.0)

        transmittance = self._colour(parts)[..., 1] / 241.0
        retardance_nm = (
            2.0 * parts["loose"]
            + 18.0 * parts["collagen"]
            + 6.0 * parts["muscle"]
            + 1.5 * parts["membrane"]
        ) * (1.0 - nuclei)

        x, y = np.meshgrid(xs, ys)
        dots = _Cells(x, y, 9.0, self._layer_seed(40), jitter=0.9)
        puncta = _disc(dots.d1, 1.3, 0.5) * (dots.attr(self._layer_seed(41)) < 0.5)
        positive_region = _smoothstep(0.40, 0.55, _value_noise(x, y, 900.0, self.seed + 1111.0))
        return {
            "transmittance": transmittance,
            "retardance_nm": retardance_nm,
            "orientation_rad": parts["fibre_angle"],
            "fl385": nuclei,
            "fl475": 0.12 * cellular * (0.6 + 0.4 * eosin),
            "fl550": (1.0 - nuclei) * (0.1 * tissue + 0.9 * eosin),
            "fl621": cellular * puncta * positive_region * (1.0 - nuclei),
        }


def linear_retarder_output(
    v1, v2, v3, orientation_rad: np.ndarray, retardance_rad: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(S1, S2, S3)`` after a linear retarder with its slow axis at ``orientation_rad``.

    A rotation of the Poincare sphere by the retardance about the slow axis's
    point on the equator. The sign convention is the one under which
    ``polscope_library.reconstruct`` returns the planted orientation (checked in
    the tests), so the demo's orientation map reads back as itself.
    """
    c, s = np.cos(2.0 * orientation_rad), np.sin(2.0 * orientation_rad)
    cd, sd = np.cos(retardance_rad), np.sin(retardance_rad)
    o1 = (c * c + s * s * cd) * v1 + c * s * (1.0 - cd) * v2 - s * sd * v3
    o2 = c * s * (1.0 - cd) * v1 + (s * s + c * c * cd) * v2 + c * sd * v3
    o3 = s * sd * v1 - c * sd * v2 + cd * v3
    return o1, o2, o3


def compensator_polarization(lca_waves: float, lcb_waves: float) -> Tuple[float, float, float]:
    """``(S1, S2, S3)`` leaving the universal compensator (polscope_library's model)."""
    da, db = 2.0 * np.pi * lca_waves, 2.0 * np.pi * lcb_waves
    return (
        float(np.cos(da)),
        float(-np.sin(da) * np.sin(db)),
        float(np.sin(da) * np.cos(db)),
    )


# --------------------------------------------------------------------------- #
# Devices
# --------------------------------------------------------------------------- #


@dataclass
class _Property:
    value: str
    allowed: Optional[List[str]] = None
    lower: Optional[float] = None
    upper: Optional[float] = None
    read_only: bool = False

    @property
    def has_limits(self) -> bool:
        return self.lower is not None and self.upper is not None


@dataclass
class _Device:
    library: str
    adapter: str
    description: str
    properties: Dict[str, _Property] = field(default_factory=dict)


@dataclass
class _Axis:
    """One motorised axis with a constant-velocity travel model."""

    position: float = 0.0
    target: float = 0.0
    speed_um_per_s: float = 1000.0
    started_at: float = 0.0
    arrives_at: float = 0.0

    def start(self, target: float, now: float) -> None:
        self.position = self.at(now)
        self.target = float(target)
        travel = abs(self.target - self.position)
        self.started_at = now
        self.arrives_at = now + max(travel / self.speed_um_per_s, 0.02 if travel > 0 else 0.0)

    def at(self, now: float) -> float:
        if now >= self.arrives_at:
            self.position = self.target
            return self.target
        frac = (now - self.started_at) / (self.arrives_at - self.started_at)
        return self.position + (self.target - self.position) * frac

    def busy(self, now: float) -> bool:
        return now < self.arrives_at

    def stop(self, now: float) -> None:
        self.position = self.at(now)
        self.target = self.position
        self.arrives_at = now


@dataclass
class _CameraSpec:
    """A camera's fixed geometry and how it turns light into counts."""

    label: str
    colour: bool
    sensor_w: int
    sensor_h: int
    #: Micrometres per pixel at the sample (10x), unbinned. Micro-Manager reports
    #: the active camera's, so QPSC can tell the two cameras apart by it.
    pixel_size_um: float = 0.65
    #: Significant bits of the monochrome camera's 16-bit format.
    bit_depth: int = 8
    #: Offset added to every monochrome frame, in counts of the deep format.
    black_level: float = 0.0
    roi: Optional[Tuple[int, int, int, int]] = None


#: Wavelength the transmitted lamp delivers through its interference filter, nm.
LAMP_WAVELENGTH_NM = 549.0

#: LED lines of ``DLED`` and the fluorophore map each one excites.
LED_LINES = ("385nm", "475nm", "550nm", "621nm")


class DemoCore:
    """A Pycro-Manager ``Core`` look-alike driving a :class:`VirtualSlide`.

    Thread-safe: every public method takes one re-entrant lock, because the
    server's handler threads, position pollers and acquisition thread all call
    into the core concurrently.
    """

    CAMERA = "DCam"
    MONO_CAMERA = "DMonoCam"
    FOCUS = "DStage"
    XY = "XYStage"
    LAMP = "DLamp"
    LED = "DLED"
    LC = "MeadowlarkLC"

    LC_A = "Retardance LC-A [in waves]"
    LC_B = "Retardance LC-B [in waves]"

    #: Monochrome counts per millisecond through clear glass with the lamp at
    #: full intensity and nothing in the way. The compensator and analyser pass
    #: about 1% of it at the swing states, so at 50 ms the swing states read
    #: about 37% of the 12-bit range on glass and the brightest birefringent
    #: stroma (whose retardance adds to the swing) about 70%.
    TRANSMITTED_COUNTS_PER_MS = 2300.0
    #: Monochrome counts per millisecond from a fluorophore density of 1 under
    #: an LED line at full intensity.
    FLUORESCENCE_COUNTS_PER_MS = 96.0
    #: Fraction of the light that stays polarized; sets the extinction ratio
    #: (about 265, polscope_library's simulator default, tuned to the rig).
    POLARIZATION = 0.9925
    #: What each crystal adds to the retardance it is told to make, in waves.
    #: A calibration finds the palette that cancels it (and the residual).
    LC_OFFSET_WAVES = (0.004, -0.012)

    def __init__(
        self,
        slide: Optional[VirtualSlide] = None,
        pixel_size_um: float = 0.65,
        sensor_px: Tuple[int, int] = (512, 512),
        mono_sensor_px: Tuple[int, int] = (640, 512),
        mono_pixel_size_um: float = 0.586,
        xy_speed_um_per_s: float = 12000.0,
        z_speed_um_per_s: float = 800.0,
        seed: int = 1,
    ):
        self._lock = threading.RLock()
        self._slide = slide or VirtualSlide()
        self._cameras: Dict[str, _CameraSpec] = {
            self.CAMERA: _CameraSpec(
                self.CAMERA,
                True,
                int(sensor_px[0]),
                int(sensor_px[1]),
                pixel_size_um=float(pixel_size_um),
            ),
            self.MONO_CAMERA: _CameraSpec(
                self.MONO_CAMERA,
                False,
                int(mono_sensor_px[0]),
                int(mono_sensor_px[1]),
                pixel_size_um=float(mono_pixel_size_um),
                bit_depth=12,
                black_level=100.0,
            ),
        }
        self._rng = np.random.default_rng(seed)
        self._timeout_ms = 5000

        self._x = _Axis(speed_um_per_s=xy_speed_um_per_s)
        self._y = _Axis(speed_um_per_s=xy_speed_um_per_s)
        self._z = _Axis(speed_um_per_s=z_speed_um_per_s)

        self._snapped: Optional[np.ndarray] = None
        self._snapped_tags: Dict[str, object] = {}
        # The specimen maps of the last monochrome field, so the five LC states
        # (and a live stream at a fixed position) compute them once.
        self._maps_key: Optional[tuple] = None
        self._maps: Dict[str, np.ndarray] = {}

        # Streaming: frames are produced on a clock at the exposure period and
        # consumed by pop_*; get_last_* reads the newest without consuming.
        self._sequence_running = False
        self._sequence_started = 0.0
        self._frames_consumed = 0
        self._buffer_capacity = 32

        self._devices: Dict[str, _Device] = {}
        self._config_groups: Dict[str, Dict[str, List[Tuple[str, str, str]]]] = {}
        self._build_devices()

    # ----- construction -------------------------------------------------- #

    def _build_devices(self) -> None:
        self._devices["Core"] = _Device(
            "Core",
            "Core",
            "Core controller",
            {
                "Camera": _Property(self.CAMERA, allowed=[self.CAMERA, self.MONO_CAMERA]),
                "Focus": _Property(self.FOCUS),
                "XYStage": _Property(self.XY),
                "Shutter": _Property(""),
                "AutoShutter": _Property("0", allowed=["0", "1"]),
                "Initialize": _Property("1", read_only=True),
                "TimeoutMs": _Property("5000"),
            },
        )
        colour = self._cameras[self.CAMERA]
        self._devices[self.CAMERA] = _Device(
            "DemoCamera",
            "DCam",
            "Demo colour camera (QPSC virtual slide)",
            {
                "Exposure": _Property("10.0000", lower=0.1, upper=10000.0),
                "Binning": _Property("1", allowed=["1", "2", "4"]),
                "PixelType": _Property("32bitRGB", allowed=["8bit", "32bitRGB"]),
                "Gain": _Property("0", lower=-5.0, upper=8.0),
                "OnCameraCCDXSize": _Property(str(colour.sensor_w), read_only=True),
                "OnCameraCCDYSize": _Property(str(colour.sensor_h), read_only=True),
                "CameraName": _Property("QPSC demo camera", read_only=True),
                "TransposeMirrorX": _Property("0", allowed=["0", "1"]),
                "TransposeMirrorY": _Property("0", allowed=["0", "1"]),
            },
        )
        mono = self._cameras[self.MONO_CAMERA]
        self._devices[self.MONO_CAMERA] = _Device(
            "DemoCamera",
            "DCam",
            "Demo 12-bit monochrome camera, 5.86 um pixels (QPSC polarization and epi ports)",
            {
                "Exposure": _Property("50.0000", lower=0.1, upper=10000.0),
                "Binning": _Property("1", allowed=["1", "2", "4"]),
                "PixelType": _Property("16bit", allowed=["8bit", "16bit"]),
                "BitDepth": _Property(str(mono.bit_depth), read_only=True),
                # GenICam-style names, so the LC-PolScope camera checks have
                # something to read: set Gain Auto to Continuous or Gamma away
                # from 1 to see them fire (and the frames change accordingly).
                "Gain": _Property("0", lower=0.0, upper=24.0),
                "Gain Auto": _Property("Off", allowed=["Off", "Continuous"]),
                "Gamma": _Property("1.0", lower=0.25, upper=4.0),
                "OnCameraCCDXSize": _Property(str(mono.sensor_w), read_only=True),
                "OnCameraCCDYSize": _Property(str(mono.sensor_h), read_only=True),
                "CameraName": _Property("QPSC demo monochrome camera", read_only=True),
                "TransposeMirrorX": _Property("0", allowed=["0", "1"]),
                "TransposeMirrorY": _Property("0", allowed=["0", "1"]),
            },
        )
        self._devices[self.FOCUS] = _Device(
            "DemoCamera",
            "DStage",
            "Demo focus stage (QPSC)",
            {
                "Position": _Property("0.0000", lower=-5000.0, upper=5000.0),
                "UseSequences": _Property("No", allowed=["No", "Yes"]),
            },
        )
        self._devices[self.XY] = _Device(
            "DemoCamera",
            "DXYStage",
            "Demo XY stage (QPSC)",
            {
                "TransposeMirrorX": _Property("0", allowed=["0", "1"]),
                "TransposeMirrorY": _Property("0", allowed=["0", "1"]),
            },
        )
        self._devices[self.LAMP] = _Device(
            "DemoCamera",
            "DLightPath",
            "Demo transmitted lamp, 549/15 filter (QPSC)",
            {
                "State": _Property("1", allowed=["0", "1"]),
                "Intensity": _Property("25", lower=0.0, upper=100.0),
            },
        )
        led = {"State": _Property("0", allowed=["0", "1"])}
        for line in LED_LINES:
            led[f"Enable-{line}"] = _Property("Off", allowed=["On", "Off"])
            led[f"Intensity-{line}"] = _Property("0", lower=0.0, upper=100.0)
        self._devices[self.LED] = _Device(
            "DemoCamera", "DLED", "Demo four-line epi LED (QPSC)", led
        )
        self._devices[self.LC] = _Device(
            "MeadowlarkLC",
            "MeadowlarkLC",
            "Demo liquid-crystal universal compensator (QPSC)",
            {
                self.LC_A: _Property("0.2500", lower=0.0, upper=1.0),
                self.LC_B: _Property("0.5000", lower=0.0, upper=1.0),
                # Read-only and computed, as on the real adapter.
                "Retardance LC-A [in nm]": _Property("", read_only=True),
                "Retardance LC-B [in nm]": _Property("", read_only=True),
                "Wavelength": _Property(f"{LAMP_WAVELENGTH_NM:g}", lower=400.0, upper=800.0),
                "Total Number of LCs": _Property("2", read_only=True),
            },
        )
        self._config_groups["Channel"] = {
            "Brightfield": [(self.LAMP, "State", "1")],
        }

    # ----- helpers ------------------------------------------------------- #

    def _device(self, name: str) -> _Device:
        try:
            return self._devices[name]
        except KeyError:
            raise RuntimeError(f"No device with label '{name}'") from None

    def _prop(self, device: str, name: str) -> _Property:
        dev = self._device(device)
        try:
            return dev.properties[name]
        except KeyError:
            raise RuntimeError(f"Property '{name}' not found on device '{device}'") from None

    def _axis(self, device: str) -> _Axis:
        if device == self.FOCUS:
            return self._z
        raise RuntimeError(f"Device '{device}' is not a single-axis stage")

    def _camera(self) -> _CameraSpec:
        return self._cameras[self._prop("Core", "Camera").value]

    def _camera_value(self, name: str) -> str:
        return self._prop(self._camera().label, name).value

    def _binning(self) -> int:
        return int(self._camera_value("Binning"))

    def _exposure_ms(self) -> float:
        return float(self._camera_value("Exposure"))

    def _components(self) -> int:
        cam = self._camera()
        if cam.colour:
            return 4 if self._camera_value("PixelType") == "32bitRGB" else 1
        return 1

    def _bytes_per_pixel(self) -> int:
        cam = self._camera()
        if cam.colour:
            return self._components()
        return 2 if self._camera_value("PixelType") == "16bit" else 1

    def _bit_depth(self) -> int:
        cam = self._camera()
        if cam.colour or self._camera_value("PixelType") == "8bit":
            return 8
        return cam.bit_depth

    def _frame_size(self) -> Tuple[int, int]:
        cam = self._camera()
        b = self._binning()
        if cam.roi is not None:
            _, _, w, h = cam.roi
            return max(1, w // b), max(1, h // b)
        return cam.sensor_w // b, cam.sensor_h // b

    def _field_centre(self, now: float) -> Tuple[float, float, float]:
        cam = self._camera()
        x, y, z = self._x.at(now), self._y.at(now), self._z.at(now)
        if cam.roi is not None:
            rx, ry, rw, rh = cam.roi
            # Offset the field centre by the ROI's displacement from the sensor centre.
            x += (rx + rw / 2.0 - cam.sensor_w / 2.0) * cam.pixel_size_um
            y += (ry + rh / 2.0 - cam.sensor_h / 2.0) * cam.pixel_size_um
        return x, y, z

    def _render_frame(self) -> np.ndarray:
        """The current field as the flat buffer MMCore would hand back."""
        if not self._camera().colour:
            return self._render_mono()
        now = time.monotonic()
        w, h = self._frame_size()
        b = self._binning()
        x, y, z = self._field_centre(now)
        lamp = self._prop(self.LAMP, "State").value == "1"
        intensity = float(self._prop(self.LAMP, "Intensity").value)
        rgb = self._slide.render(
            x,
            y,
            z,
            w,
            h,
            self._camera().pixel_size_um * b,
            self._exposure_ms(),
            intensity,
            lamp,
            self._rng,
        )
        if self._components() == 1:
            gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(
                np.uint8
            )
            return gray.reshape(-1)
        bgra = np.empty((h, w, 4), dtype=np.uint8)
        bgra[..., 0] = rgb[..., 2]
        bgra[..., 1] = rgb[..., 1]
        bgra[..., 2] = rgb[..., 0]
        bgra[..., 3] = 255
        return bgra.reshape(-1)

    # ----- the monochrome camera's optics ---------------------------------- #

    def lc_delivered_waves(self) -> Tuple[float, float]:
        """Retardance each crystal actually makes at the lamp's wavelength, in waves.

        The adapter converts the commanded waves to a retardance in nm at its own
        Wavelength setting; at 549 nm that is ``commanded * adapter / 549``
        waves. Each crystal then adds its own offset (:attr:`LC_OFFSET_WAVES`).
        """
        adapter = float(self._prop(self.LC, "Wavelength").value)
        scale = adapter / LAMP_WAVELENGTH_NM
        a = float(self._prop(self.LC, self.LC_A).value) * scale + self.LC_OFFSET_WAVES[0]
        b = float(self._prop(self.LC, self.LC_B).value) * scale + self.LC_OFFSET_WAVES[1]
        return a, b

    def instrument_residual(self, width_px: int, height_px: int) -> Tuple[np.ndarray, np.ndarray]:
        """``(retardance_nm, orientation_rad)`` of the optics' own birefringence.

        Fixed to the camera, not the stage: about 0.6 to 2.7 nm, rising left to
        right and top to bottom, with a slow-axis orientation that turns from top
        to bottom. A calibration cancels its mean, not its shape, so the edges of
        every tile still disagree -- what makes neighbouring tiles differ at their
        seams until a measured background removes it.
        """
        cam = self._camera()
        b = self._binning()
        ox, oy = (cam.roi[0], cam.roi[1]) if cam.roi is not None else (0, 0)
        cols = (ox + (np.arange(width_px) + 0.5) * b) / cam.sensor_w * 2.0 - 1.0
        rows = (oy + (np.arange(height_px) + 0.5) * b) / cam.sensor_h * 2.0 - 1.0
        u, v = np.meshgrid(cols, rows)
        retardance_nm = 0.6 + 1.6 * ((u + 1.0) / 2.0) ** 2 + 0.5 * ((v + 1.0) / 2.0) ** 2
        orientation_rad = np.radians(20.0 + 15.0 * v)
        return retardance_nm, orientation_rad

    def _specimen(self, x: float, y: float, w: int, h: int, px: float) -> Dict[str, np.ndarray]:
        key = (round(x, 3), round(y, 3), w, h, px)
        if key != self._maps_key:
            self._maps = self._slide.specimen_maps(x, y, w, h, px)
            self._maps_key = key
        return self._maps

    def _render_mono(self) -> np.ndarray:
        """Light on the monochrome camera, then the camera itself.

        Transmitted light passes the compensator, the specimen, the optics'
        residual and the circular analyser; epi fluorescence adds the enabled LED
        lines' fluorophores. The camera applies gain (or its own auto gain),
        gamma, an offset, shot and read noise, and its bit depth.
        """
        now = time.monotonic()
        cam = self._camera()
        w, h = self._frame_size()
        px = cam.pixel_size_um * self._binning()
        x, y, z = self._field_centre(now)
        exposure = self._exposure_ms()
        maps = self._specimen(x, y, w, h, px)
        signal = np.zeros((h, w), dtype=np.float64)

        if self._prop(self.LAMP, "State").value == "1":
            lamp = float(self._prop(self.LAMP, "Intensity").value) / 100.0
            a, b = self.lc_delivered_waves()
            v = compensator_polarization(a, b)
            s1, s2, s3 = linear_retarder_output(
                v[0],
                v[1],
                v[2],
                maps["orientation_rad"],
                2.0 * np.pi * maps["retardance_nm"] / LAMP_WAVELENGTH_NM,
            )
            res_nm, res_theta = self.instrument_residual(w, h)
            _, _, s3 = linear_retarder_output(
                s1, s2, s3, res_theta, 2.0 * np.pi * res_nm / LAMP_WAVELENGTH_NM
            )
            fraction = 0.5 * (1.0 + self.POLARIZATION * s3)
            signal += (
                self.TRANSMITTED_COUNTS_PER_MS * exposure * lamp * maps["transmittance"] * fraction
            )

        if self._prop(self.LED, "State").value == "1":
            for line in LED_LINES:
                if self._prop(self.LED, f"Enable-{line}").value != "On":
                    continue
                power = float(self._prop(self.LED, f"Intensity-{line}").value) / 100.0
                if power > 0:
                    signal += (
                        self.FLUORESCENCE_COUNTS_PER_MS
                        * exposure
                        * power
                        * maps["fl" + line.replace("nm", "")]
                    )

        signal = self._slide._blur(signal, self._slide.defocus_sigma_px(x, y, z, px))

        full = float(2**cam.bit_depth - 1)
        if self._camera_value("Gain Auto") == "Continuous":
            # Steer the frame mean to 45% of full scale, as an auto-gain loop would.
            mean = float(signal.mean())
            gain = min(max(0.45 * full / mean, 1.0), 16.0) if mean > 0 else 16.0
        else:
            gain = 10.0 ** (float(self._camera_value("Gain")) / 20.0)
        signal *= gain
        gamma = float(self._camera_value("Gamma"))
        if abs(gamma - 1.0) > 1e-6:
            signal = full * np.power(np.clip(signal / full, 0.0, None), 1.0 / gamma)
        noise_sigma = np.sqrt(9.0 + 0.25 * signal)
        counts = cam.black_level + signal + self._rng.normal(0.0, 1.0, signal.shape) * noise_sigma
        counts = np.clip(np.rint(counts), 0.0, full)
        if self._camera_value("PixelType") == "8bit":
            return (counts / (full + 1.0) * 256.0).astype(np.uint8).reshape(-1)
        return counts.astype(np.uint16).reshape(-1)

    def _tags(self) -> Dict[str, object]:
        w, h = self._frame_size()
        now = time.monotonic()
        if self._camera().colour:
            pixel_type = "RGB32" if self._components() == 4 else "GRAY8"
        else:
            pixel_type = "GRAY16" if self._bytes_per_pixel() == 2 else "GRAY8"
        return {
            "Width": w,
            "Height": h,
            "PixelType": pixel_type,
            "Camera": self._camera().label,
            "Exposure-ms": self._exposure_ms(),
            "Binning": self._binning(),
            "XPositionUm": self._x.at(now),
            "YPositionUm": self._y.at(now),
            "ZPositionUm": self._z.at(now),
        }

    def _frame_period_s(self) -> float:
        return max(self._exposure_ms() / 1000.0, 0.01)

    def _frames_produced(self) -> int:
        if not self._sequence_running:
            return 0
        return int((time.monotonic() - self._sequence_started) / self._frame_period_s())

    # ----- introspection ------------------------------------------------- #

    def get_version_info(self) -> str:
        return "MMCore version 11.0 (QPSC demo microscope -- no hardware attached)"

    def set_timeout_ms(self, ms: int) -> None:
        with self._lock:
            self._timeout_ms = int(ms)

    def get_loaded_devices(self) -> StrVector:
        with self._lock:
            return StrVector(self._devices.keys())

    def get_device_library(self, device: str) -> str:
        with self._lock:
            return self._device(device).library

    def get_device_name(self, device: str) -> str:
        with self._lock:
            return self._device(device).adapter

    def get_device_description(self, device: str) -> str:
        with self._lock:
            return self._device(device).description

    def get_camera_device(self) -> str:
        return self.get_property("Core", "Camera")

    def get_focus_device(self) -> str:
        return self.get_property("Core", "Focus")

    def set_focus_device(self, device: str) -> None:
        with self._lock:
            self._device(device)
            self._prop("Core", "Focus").value = device

    def get_xy_stage_device(self) -> str:
        return self.get_property("Core", "XYStage")

    # ----- properties ---------------------------------------------------- #

    def get_device_property_names(self, device: str) -> StrVector:
        with self._lock:
            return StrVector(self._device(device).properties.keys())

    def get_property(self, device: str, name: str) -> str:
        with self._lock:
            if device == self.FOCUS and name == "Position":
                return f"{self._z.at(time.monotonic()):.4f}"
            if device == self.LC and name.endswith("[in nm]"):
                waves = self._prop(self.LC, name.replace("[in nm]", "[in waves]")).value
                wavelength = float(self._prop(self.LC, "Wavelength").value)
                return f"{float(waves) * wavelength:.2f}"
            return self._prop(device, name).value

    def set_property(self, device: str, name: str, value) -> None:
        with self._lock:
            prop = self._prop(device, name)
            if prop.read_only:
                raise RuntimeError(f"Property '{name}' on '{device}' is read-only")
            text = str(value)
            if prop.allowed is not None and text not in prop.allowed:
                raise RuntimeError(
                    f"Invalid property value '{text}' for {device}-{name}; allowed: {prop.allowed}"
                )
            if prop.has_limits:
                number = float(text)
                if number < prop.lower or number > prop.upper:
                    raise RuntimeError(
                        f"Value {text} for {device}-{name} is outside [{prop.lower}, {prop.upper}]"
                    )
            if device == self.FOCUS and name == "Position":
                self._z.start(float(text), time.monotonic())
                return
            if device in self._cameras and name == "Exposure":
                text = f"{float(text):.4f}"
            prop.value = text

    def get_allowed_property_values(self, device: str, name: str) -> StrVector:
        with self._lock:
            return StrVector(self._prop(device, name).allowed or [])

    def is_property_read_only(self, device: str, name: str) -> bool:
        with self._lock:
            return self._prop(device, name).read_only

    def has_property_limits(self, device: str, name: str) -> bool:
        with self._lock:
            return self._prop(device, name).has_limits

    def get_property_lower_limit(self, device: str, name: str) -> float:
        with self._lock:
            prop = self._prop(device, name)
            return float(prop.lower) if prop.lower is not None else 0.0

    def get_property_upper_limit(self, device: str, name: str) -> float:
        with self._lock:
            prop = self._prop(device, name)
            return float(prop.upper) if prop.upper is not None else 0.0

    # ----- config groups ------------------------------------------------- #

    def set_config(self, group: str, preset: str) -> None:
        with self._lock:
            try:
                settings = self._config_groups[group][preset]
            except KeyError:
                raise RuntimeError(f"Config '{preset}' not found in group '{group}'") from None
            for device, name, value in settings:
                self.set_property(device, name, value)

    def wait_for_config(self, group: str, preset: str) -> None:
        self.wait_for_system()

    def get_available_config_groups(self) -> StrVector:
        with self._lock:
            return StrVector(self._config_groups.keys())

    def get_available_configs(self, group: str) -> StrVector:
        with self._lock:
            return StrVector(self._config_groups.get(group, {}).keys())

    def get_current_config(self, group: str) -> str:
        """The preset whose settings all match the current state, or "" (as MMCore)."""
        with self._lock:
            for preset, settings in self._config_groups.get(group, {}).items():
                if all(self.get_property(d, p) == v for d, p, v in settings):
                    return preset
            return ""

    # ----- stages -------------------------------------------------------- #

    def set_position(self, *args) -> None:
        # MMCore overloads: set_position(z) targets the current focus device,
        # set_position(device, z) names one.
        if len(args) == 1:
            device, position = self.get_focus_device(), args[0]
        elif len(args) == 2:
            device, position = args
        else:
            raise TypeError("set_position expects (z) or (device, z)")
        with self._lock:
            self._axis(device).start(float(position), time.monotonic())

    def get_position(self, device: Optional[str] = None) -> float:
        with self._lock:
            return self._axis(device or self.get_focus_device()).at(time.monotonic())

    def set_xy_position(self, *args) -> None:
        # MMCore accepts both (x, y) and (device, x, y).
        if len(args) == 3:
            device, x, y = args
        elif len(args) == 2:
            device, (x, y) = self.XY, args
        else:
            raise TypeError("set_xy_position expects (x, y) or (device, x, y)")
        with self._lock:
            if device != self.XY:
                raise RuntimeError(f"Device '{device}' is not an XY stage")
            now = time.monotonic()
            self._x.start(float(x), now)
            self._y.start(float(y), now)

    def get_x_position(self, device: Optional[str] = None) -> float:
        with self._lock:
            return self._x.at(time.monotonic())

    def get_y_position(self, device: Optional[str] = None) -> float:
        with self._lock:
            return self._y.at(time.monotonic())

    def home(self, device: str) -> None:
        with self._lock:
            now = time.monotonic()
            if device == self.XY:
                self._x.start(0.0, now)
                self._y.start(0.0, now)
            else:
                self._axis(device).start(0.0, now)

    def stop(self, device: str) -> None:
        with self._lock:
            now = time.monotonic()
            if device == self.XY:
                self._x.stop(now)
                self._y.stop(now)
            else:
                self._axis(device).stop(now)

    def device_busy(self, device: str) -> bool:
        with self._lock:
            now = time.monotonic()
            if device == self.XY:
                return self._x.busy(now) or self._y.busy(now)
            if device == self.FOCUS:
                return self._z.busy(now)
            self._device(device)
            return False

    def wait_for_device(self, device: str) -> None:
        deadline = time.monotonic() + self._timeout_ms / 1000.0
        while self.device_busy(device):
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"Wait for device '{device}' timed out after {self._timeout_ms} ms"
                )
            time.sleep(0.002)

    def wait_for_system(self) -> None:
        self.wait_for_device(self.XY)
        self.wait_for_device(self.FOCUS)

    # ----- camera: geometry ---------------------------------------------- #

    def get_image_width(self) -> int:
        with self._lock:
            return self._frame_size()[0]

    def get_image_height(self) -> int:
        with self._lock:
            return self._frame_size()[1]

    def get_number_of_components(self) -> int:
        with self._lock:
            return self._components()

    def get_bytes_per_pixel(self) -> int:
        with self._lock:
            return self._bytes_per_pixel()

    def get_image_bit_depth(self) -> int:
        with self._lock:
            return self._bit_depth()

    def get_image_buffer_size(self) -> int:
        with self._lock:
            w, h = self._frame_size()
            return w * h * self._bytes_per_pixel()

    def get_pixel_size_um(self) -> float:
        with self._lock:
            return self._camera().pixel_size_um * self._binning()

    def set_roi(self, x: int, y: int, w: int, h: int) -> None:
        with self._lock:
            cam = self._camera()
            if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > cam.sensor_w or y + h > cam.sensor_h:
                raise RuntimeError(
                    f"ROI ({x}, {y}, {w}, {h}) does not fit the {cam.sensor_w}x{cam.sensor_h} sensor"
                )
            cam.roi = (int(x), int(y), int(w), int(h))

    def clear_roi(self) -> None:
        with self._lock:
            self._camera().roi = None

    def get_roi(self) -> Tuple[int, int, int, int]:
        with self._lock:
            cam = self._camera()
            return cam.roi if cam.roi is not None else (0, 0, cam.sensor_w, cam.sensor_h)

    # ----- camera: exposure ---------------------------------------------- #

    def set_exposure(self, exposure_ms: float) -> None:
        self.set_property(self.get_camera_device(), "Exposure", exposure_ms)

    def get_exposure(self) -> float:
        return float(self.get_property(self.get_camera_device(), "Exposure"))

    # ----- camera: snap -------------------------------------------------- #

    def snap_image(self) -> None:
        with self._lock:
            if self._sequence_running:
                raise RuntimeError("Cannot snap while a sequence acquisition is running")
            exposure_s = self._exposure_ms() / 1000.0
        # Hold the shutter open for the exposure, like a real camera, but keep
        # the lock free so position polls keep answering.
        time.sleep(min(exposure_s, 0.5))
        with self._lock:
            self._snapped = self._render_frame()
            self._snapped_tags = self._tags()

    def get_image(self) -> np.ndarray:
        with self._lock:
            if self._snapped is None:
                raise RuntimeError("No image has been snapped")
            return self._snapped

    def get_tagged_image(self) -> TaggedImage:
        with self._lock:
            return TaggedImage(self.get_image(), dict(self._snapped_tags))

    # ----- camera: streaming --------------------------------------------- #

    def start_continuous_sequence_acquisition(self, interval_ms: float = 0.0) -> None:
        with self._lock:
            self._sequence_running = True
            self._sequence_started = time.monotonic()
            self._frames_consumed = 0

    def start_sequence_acquisition(self, *args) -> None:
        self.start_continuous_sequence_acquisition(0.0)

    def stop_sequence_acquisition(self) -> None:
        with self._lock:
            self._sequence_running = False

    def is_sequence_running(self) -> bool:
        with self._lock:
            return self._sequence_running

    def get_remaining_image_count(self) -> int:
        with self._lock:
            return max(
                0, min(self._frames_produced() - self._frames_consumed, self._buffer_capacity)
            )

    def clear_circular_buffer(self) -> None:
        with self._lock:
            self._frames_consumed = self._frames_produced()

    def pop_next_image(self) -> np.ndarray:
        with self._lock:
            if self.get_remaining_image_count() == 0:
                raise RuntimeError("Circular buffer is empty")
            self._frames_consumed += 1
            return self._render_frame()

    def pop_next_tagged_image(self) -> TaggedImage:
        with self._lock:
            pix = self.pop_next_image()
            return TaggedImage(pix, self._tags())

    def get_last_image(self) -> np.ndarray:
        with self._lock:
            if self.get_remaining_image_count() == 0 and self._frames_produced() == 0:
                raise RuntimeError("Circular buffer is empty")
            return self._render_frame()

    def get_last_tagged_image(self) -> TaggedImage:
        with self._lock:
            return TaggedImage(self.get_last_image(), self._tags())

    # ----- demo-only introspection -------------------------------------- #

    @property
    def slide(self) -> VirtualSlide:
        return self._slide


class _DemoLive:
    """``studio.live()`` -- live mode is just a sequence acquisition here."""

    def __init__(self, core: DemoCore):
        self._core = core

    def set_live_mode(self, on: bool) -> None:
        if on:
            if not self._core.is_sequence_running():
                self._core.start_continuous_sequence_acquisition(0.0)
        else:
            self._core.stop_sequence_acquisition()

    def is_live_mode_on(self) -> bool:
        return self._core.is_sequence_running()


class DemoStudio:
    """A Pycro-Manager ``Studio`` look-alike; only ``live()`` is used."""

    def __init__(self, core: DemoCore):
        self._live = _DemoLive(core)

    def live(self) -> _DemoLive:
        return self._live
