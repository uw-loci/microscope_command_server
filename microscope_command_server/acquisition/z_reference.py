"""Predicted focus Z from the slide's reference focus points, and the Z band autofocus may use.

QPSC sends the slide's setup focus points (``--z-reference "x,y,z;..."``, stage um, for the
objective in use) and the insert's sample-side limit (``--z-limit``). Every autofocus of the
acquisition then searches only inside a band around the Z those points predict at the tile,
and a search that cannot find focus inside it images the tile at the predicted Z.

Pure: no hardware, no configuration manager. The stage-limit and insert-limit helpers are
shared with the streaming autofocus handler.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: A plane has three unknowns, so it needs at least this many points.
PLANE_MIN_POINTS = 3

#: The keys of the ``z_band`` section of autofocus_<scope>.yml, all required.
Z_BAND_KEYS = (
    "tissue_height_um",
    "min_prediction_error_um",
    "plane_min_spread_um",
    "max_slide_tilt_um_per_mm",
)


@dataclass(frozen=True)
class ZBandSettings:
    """The band's tuning values, from the ``z_band`` section of autofocus_<scope>.yml.

    Attributes:
        tissue_height_um: allowance for section topography off the reference plane, um
        min_prediction_error_um: smallest one-sigma error claimed for a prediction, um
        plane_min_spread_um: RMS spread (um) the points need along their narrowest direction
            before a plane is fitted; with less, the nearest point predicts
        max_slide_tilt_um_per_mm: tilt allowed per mm of distance from the nearest point
    """

    tissue_height_um: float
    min_prediction_error_um: float
    plane_min_spread_um: float
    max_slide_tilt_um_per_mm: float

    @staticmethod
    def from_section(section: Any) -> Tuple[Optional["ZBandSettings"], Optional[str]]:
        """Read the section.

        Args:
            section: the ``z_band`` mapping, or None when the YAML has none
        Returns:
            (settings, None), or (None, why) when the section is missing or a value is not a
            non-negative number
        """
        if not isinstance(section, dict):
            return None, "autofocus YAML has no z_band section"
        values = {}
        for key in Z_BAND_KEYS:
            try:
                value = float(section[key])
            except (KeyError, TypeError, ValueError):
                return None, f"z_band.{key} is missing or not a number"
            if not math.isfinite(value) or value < 0:
                return None, f"z_band.{key} must be a non-negative number, got {section[key]!r}"
            values[key] = value
        return ZBandSettings(**values), None


def parse_z_reference(text: str) -> List[Tuple[float, float, float]]:
    """``"x,y,z;x,y,z;..."`` -> list of ``(x, y, z)`` in um. Raises ValueError when malformed."""
    points = []
    for chunk in str(text).split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [p.strip() for p in chunk.split(",")]
        if len(parts) != 3:
            raise ValueError(f"--z-reference point {chunk!r} is not x,y,z")
        x, y, z = (float(p) for p in parts)
        if not all(math.isfinite(v) for v in (x, y, z)):
            raise ValueError(f"--z-reference point {chunk!r} is not finite")
        points.append((x, y, z))
    if not points:
        raise ValueError("--z-reference holds no points")
    return points


def stage_z_limits(settings: Any) -> Tuple[Optional[float], Optional[float]]:
    """``(low, high)`` from ``stage.limits.z_um`` in the microscope YAML; None where missing."""
    try:
        z_um = settings.get("stage", {}).get("limits", {}).get("z_um", {})
        low = z_um.get("low")
        high = z_um.get("high")
        return (
            float(low) if low is not None else None,
            float(high) if high is not None else None,
        )
    except Exception:
        return (None, None)


def narrow_z_limits_to_insert(
    z_low: Optional[float],
    z_high: Optional[float],
    insert_z_limit: Optional[float],
    retract_sign: Optional[float],
    current_z: float,
) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    """Pull one stage Z limit in to the insert's sample-side limit.

    ``stage.limits.z_um`` is the hardware's travel envelope; on PPM it is about seven
    times wider than any focus range, so it stops nothing short of the end stop. The
    insert's ``z_limit_um`` is the bound on the SAMPLE side, measured by the operator
    with the thickest sample the insert carries in focus. It replaces whichever of
    ``z_low``/``z_high`` lies toward the sample:

    * ``retract_sign`` positive (increasing Z retracts): the sample is toward lower Z,
      so the limit is a floor and narrows ``z_low``.
    * ``retract_sign`` negative: a ceiling, narrowing ``z_high``.
    * ``retract_sign`` unknown: the limit is by definition on the sample side of where
      the stage is now, so the side is read off its position relative to ``current_z``.
      A limit equal to the current Z cannot be oriented and is ignored.

    Returns ``(z_low, z_high, side)`` with ``side`` one of ``"low"``, ``"high"`` or
    ``None`` when nothing was narrowed. Narrowing only ever moves a limit toward the
    sample side's opposite -- it never widens.
    """
    if insert_z_limit is None:
        return z_low, z_high, None
    if retract_sign is not None and retract_sign > 0:
        side = "low"
    elif retract_sign is not None and retract_sign < 0:
        side = "high"
    elif insert_z_limit < current_z:
        side = "low"
    elif insert_z_limit > current_z:
        side = "high"
    else:
        return z_low, z_high, None
    if side == "low":
        return (
            insert_z_limit if z_low is None else max(z_low, insert_z_limit),
            z_high,
            side,
        )
    return (
        z_low,
        insert_z_limit if z_high is None else min(z_high, insert_z_limit),
        side,
    )


@dataclass(frozen=True)
class ZPrediction:
    """Predicted focus Z at one XY, its one-sigma error (um), and ``"plane"`` or ``"nearest point"``."""

    z: float
    error_um: float
    source: str


@dataclass(frozen=True)
class ZBand:
    """The Z range autofocus may use at one tile.

    ``predicted_z`` is the reference prediction moved inside ``[low, high]`` (it differs from
    ``raw_predicted_z`` only when a stage or insert limit cuts the band). ``empty`` is True
    when the limits leave nothing of the band; ``low == high`` then.
    """

    low: float
    high: float
    predicted_z: float
    raw_predicted_z: float
    error_um: float
    half_width_um: float
    source: str
    empty: bool = False

    @property
    def bounds(self) -> Tuple[float, float]:
        return (self.low, self.high)

    def contains(self, z: float, tolerance_um: float = 0.5) -> bool:
        return self.low - tolerance_um <= z <= self.high + tolerance_um

    def clamp(self, z: float) -> float:
        return min(max(z, self.low), self.high)

    def side_of(self, z: float, tolerance_um: float = 0.5) -> Optional[str]:
        """``"low"`` or ``"high"`` when ``z`` lies outside the band, else None."""
        if z < self.low - tolerance_um:
            return "low"
        if z > self.high + tolerance_um:
            return "high"
        return None


class ZReference:
    """The slide's reference focus points, and the focus Z they predict at any XY."""

    def __init__(self, points: Sequence[Tuple[float, float, float]], settings: ZBandSettings):
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        if len(pts) == 0:
            raise ValueError("ZReference needs at least one point")
        self.settings = settings
        self.points = pts
        self._center = pts[:, :2].mean(axis=0)
        self._plane = self._fit_plane(pts)

    @property
    def has_plane(self) -> bool:
        return self._plane is not None

    def _fit_plane(self, pts: np.ndarray):
        n = len(pts)
        if n < PLANE_MIN_POINTS:
            return None
        d = pts[:, :2] - self._center
        # Spread along the narrowest direction: zero for collinear points.
        minor = math.sqrt(max(0.0, float(np.linalg.eigvalsh(np.cov(d.T, bias=True))[0])))
        if minor < self.settings.plane_min_spread_um:
            return None
        design = np.column_stack([np.ones(n), d])
        coef, *_ = np.linalg.lstsq(design, pts[:, 2], rcond=None)
        residuals = pts[:, 2] - design @ coef
        rms = math.sqrt(float(residuals @ residuals) / (n - 3)) if n > 3 else 0.0
        return (
            coef,
            np.linalg.inv(design.T @ design),
            max(rms, self.settings.min_prediction_error_um),
        )

    def predict(self, x: float, y: float) -> ZPrediction:
        """Focus Z at ``(x, y)`` with its error.

        With a plane the error is the least-squares prediction error
        ``sigma * sqrt(1 + x0' (X'X)^-1 x0)``: the residual scatter near the points' centroid,
        growing with the square of the distance outside them because the tilt's own
        uncertainty is multiplied by the lever arm. Without a plane it is the nearest point's
        Z, wrong by up to ``max_slide_tilt_um_per_mm`` times the distance to it.
        """
        if self._plane is not None:
            coef, cov, sigma = self._plane
            x0 = np.array([1.0, x - self._center[0], y - self._center[1]])
            z = float(x0 @ coef)
            error = sigma * math.sqrt(1.0 + float(x0 @ cov @ x0))
            return ZPrediction(z, error, "plane")
        dists = np.hypot(self.points[:, 0] - x, self.points[:, 1] - y)
        i = int(np.argmin(dists))
        s = self.settings
        error = s.min_prediction_error_um + s.max_slide_tilt_um_per_mm * float(dists[i]) / 1000.0
        return ZPrediction(float(self.points[i, 2]), error, "nearest point")

    def band_at(
        self,
        x: float,
        y: float,
        search_range_um: float,
        stage_low: Optional[float] = None,
        stage_high: Optional[float] = None,
        insert_z_limit: Optional[float] = None,
        retract_sign: Optional[float] = None,
    ) -> ZBand:
        """The band at ``(x, y)``: prediction +/- (search range + 2 x error + tissue allowance).

        Then narrowed to the stage travel and to the insert's sample-side limit (placed by
        :func:`narrow_z_limits_to_insert`, oriented from the predicted focus when the retract
        direction is not declared).
        """
        pred = self.predict(x, y)
        half = float(search_range_um) + 2.0 * pred.error_um + self.settings.tissue_height_um
        low, high = pred.z - half, pred.z + half
        if stage_low is not None:
            low = max(low, stage_low)
        if stage_high is not None:
            high = min(high, stage_high)
        low, high, _ = narrow_z_limits_to_insert(low, high, insert_z_limit, retract_sign, pred.z)
        empty = low > high
        if empty:
            # The limits exclude the whole band: hold at the limit nearest the prediction.
            edge = low if pred.z < low else high
            low = high = edge
        return ZBand(
            low=float(low),
            high=float(high),
            predicted_z=float(min(max(pred.z, low), high)),
            raw_predicted_z=pred.z,
            error_um=pred.error_um,
            half_width_um=half,
            source=pred.source,
            empty=empty,
        )

    def describe(self) -> Dict[str, Any]:
        """Summary for the log."""
        return {
            "points": len(self.points),
            "model": "plane" if self._plane is not None else "nearest point",
            "sigma_um": round(self._plane[2], 3) if self._plane is not None else None,
        }
