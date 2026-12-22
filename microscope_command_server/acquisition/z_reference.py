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

#: The keys of the ``z_band`` section of autofocus_<scope>.yml, all required.
Z_BAND_KEYS = (
    "tissue_height_um",
    "min_prediction_error_um",
    "slide_tilt_um_per_mm",
)


@dataclass(frozen=True)
class ZBandSettings:
    """The band's tuning values, from the ``z_band`` section of autofocus_<scope>.yml.

    Attributes:
        tissue_height_um: allowance for section topography off the reference plane, um
        min_prediction_error_um: smallest one-sigma scatter assumed for one reference point, um
        slide_tilt_um_per_mm: how much slides tilt on this stage: the one-sigma tilt along
            each of X and Y, measured over many slides
    """

    tissue_height_um: float
    min_prediction_error_um: float
    slide_tilt_um_per_mm: float

    @staticmethod
    def from_section(section: Any) -> Tuple[Optional["ZBandSettings"], Optional[str]]:
        """Read the section.

        Args:
            section: the ``z_band`` mapping, or None when the YAML has none
        Returns:
            (settings, None), or (None, why) when the section is missing or a value is not a
            non-negative number (``min_prediction_error_um`` must be above zero)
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
        if values["min_prediction_error_um"] == 0:
            return None, "z_band.min_prediction_error_um must be above zero"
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
    """Predicted focus Z at one XY and its one-sigma error, um."""

    z: float
    error_um: float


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
    """The reference focus points of one piece of tissue, and the focus Z they predict at any XY.

    The focus surface is taken to be a tilted plane. Before any point is measured, the tilt along
    X and along Y is only known to be of the usual size (``slide_tilt_um_per_mm``); the points then
    narrow it down as far as they can, direction by direction. Points far apart fix the tilt along
    the line between them; points close together, or a direction they do not span, leave it nearly
    unknown, and the error grows with distance that way. One, two, collinear and spread-out points
    are the same calculation (a Gaussian-process prediction with a linear kernel), so nothing
    switches at a point count.

    Two points always fit a line exactly, so a fit cannot vouch for itself. Heights that differ by
    more than usual tilts explain are therefore put down to scatter in the heights, not to a steep
    slope: the scatter of one point is the most likely value given all of them (restricted
    likelihood), never below ``min_prediction_error_um``. The prediction then stays near the points
    and its error grows to cover their disagreement.
    """

    def __init__(self, points: Sequence[Tuple[float, float, float]], settings: ZBandSettings):
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        if len(pts) == 0:
            raise ValueError("ZReference needs at least one point")
        self.settings = settings
        self.points = pts
        self._center = pts[:, :2].mean(axis=0)
        self._offsets_mm = (pts[:, :2] - self._center) / 1000.0
        floor = settings.min_prediction_error_um
        best = self._solve(floor)
        spread = float(np.ptp(pts[:, 2]))
        if spread > floor:
            for scatter in np.geomspace(floor, spread, 60)[1:]:
                candidate = self._solve(float(scatter))
                if candidate["likelihood"] > best["likelihood"] + 1e-9:
                    best = candidate
        self._fit = best

    def _solve(self, scatter: float) -> Dict[str, Any]:
        """The plane for one assumed scatter per point, and how likely the heights are under it."""
        d = self._offsets_mm
        n = len(d)
        cov = scatter**2 * np.eye(n) + self.settings.slide_tilt_um_per_mm**2 * d @ d.T
        inv = np.linalg.inv(cov)
        ones = np.ones(n)
        total = float(ones @ inv @ ones)
        mean = float(ones @ inv @ self.points[:, 2]) / total
        residual = self.points[:, 2] - mean
        likelihood = -0.5 * (
            np.linalg.slogdet(cov)[1] + math.log(total) + float(residual @ inv @ residual)
        )
        return {
            "scatter": scatter,
            "inv": inv,
            "total": total,
            "mean": mean,
            "pull": inv @ residual,
            "likelihood": likelihood,
        }

    @property
    def scatter_um(self) -> float:
        """One-sigma scatter of a reference point about the plane, um."""
        return self._fit["scatter"]

    def predict(self, x: float, y: float) -> ZPrediction:
        """Focus Z at ``(x, y)`` with its error: what the points leave unknown there, plus scatter."""
        fit = self._fit
        tilt = self.settings.slide_tilt_um_per_mm
        at = (np.array([x, y], dtype=float) - self._center) / 1000.0
        k = tilt**2 * self._offsets_mm @ at
        level = 1.0 - float(k @ fit["inv"].sum(axis=1))
        variance = (
            fit["scatter"] ** 2
            + tilt**2 * float(at @ at)
            - float(k @ fit["inv"] @ k)
            + level**2 / fit["total"]
        )
        return ZPrediction(
            fit["mean"] + float(k @ fit["pull"]), math.sqrt(max(variance, fit["scatter"] ** 2))
        )

    def tilt(self) -> Dict[str, float]:
        """The estimated tilt, and how well it is known in the best and worst known directions.

        Returns:
            ``x`` and ``y`` tilt, ``known`` and ``unknown`` one-sigma errors, all um/mm, and
            ``direction_deg``, the stage direction ``known`` applies to (0 along X)
        """
        tilt = self.settings.slide_tilt_um_per_mm
        d = self._offsets_mm
        slope = tilt**2 * d.T @ self._fit["pull"]
        if tilt == 0:
            return {"x": 0.0, "y": 0.0, "known": 0.0, "unknown": 0.0, "direction_deg": 0.0}
        information = np.eye(2) / tilt**2 + d.T @ d / self._fit["scatter"] ** 2
        values, vectors = np.linalg.eigh(information)
        best = vectors[:, 1]
        return {
            "x": float(slope[0]),
            "y": float(slope[1]),
            "known": float(1.0 / math.sqrt(values[1])),
            "unknown": float(1.0 / math.sqrt(values[0])),
            "direction_deg": float(math.degrees(math.atan2(best[1], best[0])) % 180.0),
        }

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
            empty=empty,
        )

    def describe(self) -> str:
        """The reference in words, for the log."""
        t = self.tilt()
        text = f"{len(self.points)} point(s), tilt X {t['x']:+.1f} Y {t['y']:+.1f} um/mm, "
        if len(self.points) == 1:
            text += f"unknown to +/- {2 * t['unknown']:.1f} um/mm (one point shows no tilt)"
        else:
            text += (
                f"known to +/- {2 * t['known']:.1f} along {t['direction_deg']:.0f} deg and "
                f"+/- {2 * t['unknown']:.1f} across, point scatter {self.scatter_um:.1f} um"
            )
        return text

    @property
    def points_disagree(self) -> bool:
        """Whether the heights differ by more than the usual slide tilt and focus scatter explain."""
        return self.scatter_um > self.settings.min_prediction_error_um + (
            self.settings.tissue_height_um
        )


def tissue_pieces(tiles: Sequence[Tuple[float, float]], link_um: float) -> np.ndarray:
    """Label tiles by connected piece: tiles closer than ``link_um`` belong together.

    Returns:
        one integer label per tile, from 0
    """
    xy = np.asarray(tiles, dtype=float).reshape(-1, 2)
    labels = np.full(len(xy), -1, dtype=int)
    piece = 0
    for start in range(len(xy)):
        if labels[start] >= 0:
            continue
        labels[start] = piece
        frontier = [start]
        while frontier:
            i = frontier.pop()
            near = np.hypot(xy[:, 0] - xy[i, 0], xy[:, 1] - xy[i, 1]) <= link_um
            new = np.flatnonzero(near & (labels < 0))
            labels[new] = piece
            frontier.extend(new.tolist())
        piece += 1
    return labels


class RegionZReference:
    """Reference focus for one acquired region: each connected piece uses only its own points.

    Separate pieces of tissue sit at unrelated heights, so a point measured on one says nothing
    about another. A point belongs to a piece when it lies within one field of view of one of the
    piece's tiles. A piece without a point has no band.
    """

    def __init__(
        self,
        points: Sequence[Tuple[float, float, float]],
        tiles: Sequence[Tuple[float, float]],
        fov_diagonal_um: float,
        settings: ZBandSettings,
    ):
        self._tiles = np.asarray(tiles, dtype=float).reshape(-1, 2)
        if len(self._tiles) == 0:
            raise ValueError("RegionZReference needs at least one tile")
        # Neighboring tiles, diagonal ones included, are closer than one field diagonal.
        self._labels = tissue_pieces(self._tiles, fov_diagonal_um)
        by_piece: Dict[int, List[Tuple[float, float, float]]] = {}
        self.unused = 0
        for point in points:
            distance, label = self._nearest(point[0], point[1])
            if distance <= fov_diagonal_um:
                by_piece.setdefault(label, []).append(point)
            else:
                self.unused += 1
        self.pieces = int(self._labels.max()) + 1
        self.references = {label: ZReference(p, settings) for label, p in by_piece.items()}

    def _nearest(self, x: float, y: float) -> Tuple[float, int]:
        d = np.hypot(self._tiles[:, 0] - x, self._tiles[:, 1] - y)
        i = int(np.argmin(d))
        return float(d[i]), int(self._labels[i])

    def reference_at(self, x: float, y: float) -> Optional[ZReference]:
        """The reference of the piece the tile at ``(x, y)`` belongs to, or None without one."""
        return self.references.get(self._nearest(x, y)[1])
