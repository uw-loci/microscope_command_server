"""Background collection at several nearby positions, combined into one consensus background.

On a dirty slide a background taken at one spot carries that spot's dust or fibers into every
tile. Here the normal collection runs at each position of a small grid around the operator's
spot; each background image is then replaced by the per-pixel consensus of that image across the
positions, so debris that moves with the slide drops out while dust on the optics stays.

The collection itself is not changed: it runs once per position into its own folder, with the
operator's spot last, so the stage ends where it started and the exposures recorded from that
run are the operator's.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import tifffile

from microscope_control.hardware import Position
from microscope_imageprocessing.correction.consensus import (
    clip_offsets,
    consensus_background,
    find_outliers,
    grid_offsets,
    scale_to_exposure,
)
from microscope_imageprocessing.io.writer import ome_tiff_writer

#: Fewer positions than this left after dropping outliers: keep them all instead.
MIN_POSITIONS_AFTER_DROP = 3

#: Written beside the backgrounds of a consensus collection; removed by a single-position one.
RECORD_FILE = "background_positions.json"


def stage_xy_limits(settings: dict) -> Optional[dict]:
    """The stage's XY travel from the config (``stage.limits.x_um/y_um.low/high``), or None.

    Low and high are the two ends of travel in either order (on some stages the low end is the
    larger number), so each axis is returned as its range.
    """
    limits = (settings or {}).get("stage", {}).get("limits", {})
    out = {}
    for axis in ("x", "y"):
        ends = limits.get(f"{axis}_um", {})
        low, high = ends.get("low"), ends.get("high")
        if low is not None and high is not None:
            out[f"{axis}_min"] = float(min(low, high))
            out[f"{axis}_max"] = float(max(low, high))
        elif low is not None:
            out[f"{axis}_min"] = float(low)
        elif high is not None:
            out[f"{axis}_max"] = float(high)
    return out or None


def collect_consensus_background(
    positions: int,
    spacing_um: float,
    output_folder: str,
    hardware,
    collect: Callable[[str], Dict],
    logger,
) -> Dict:
    """Runs ``collect`` at each position and writes the consensus backgrounds to ``output_folder``.

    Args:
        positions: how many positions (1 runs ``collect`` once, as before).
        spacing_um: distance between neighboring positions; 0 or less uses one field of view
            (the larger side of ``hardware.get_fov()``).
        output_folder: where the backgrounds are written, as ``collect`` would write them.
        hardware: the microscope (get_current_position, move_to_position, settings).
        collect: runs the normal collection into the folder it is given and returns its result.
        logger: logger.

    Returns:
        The operator's-spot result from ``collect``, with a "consensus" entry when positions > 1:
        requested and used positions (stage um), dropped ones, spacing and per-position deviation.
    """
    if positions <= 1:
        # A single-position collection replaces the images, so an older consensus record no
        # longer describes them.
        (Path(output_folder) / RECORD_FILE).unlink(missing_ok=True)
        return collect(output_folder)

    if not spacing_um or spacing_um <= 0:
        fov = hardware.get_fov()
        spacing_um = float(max(fov)) if fov else 0.0
        if spacing_um <= 0:
            raise ValueError(
                "Consensus background: no spacing given and the camera reports no field of view"
            )
        logger.info("Consensus background: spacing one field of view, %.1f um", spacing_um)
    start = hardware.get_current_position()
    offsets = clip_offsets(
        grid_offsets(positions, spacing_um),
        (start.x, start.y),
        stage_xy_limits(getattr(hardware, "settings", None)),
    )
    if len(offsets) < 2:
        logger.warning(
            "Consensus background: only the operator's spot fits inside the stage limits; "
            "collecting at that spot alone"
        )
        (Path(output_folder) / RECORD_FILE).unlink(missing_ok=True)
        return collect(output_folder)
    # The operator's spot last: the stage ends where it started, and the collection run there is
    # the one whose exposures are recorded.
    order = offsets[1:] + offsets[:1]
    work = Path(output_folder) / f"_consensus_{time.strftime('%Y%m%d_%H%M%S')}"
    results: List[Dict] = []
    folders: List[Path] = []
    stage_xy: List[tuple] = []
    try:
        for i, (dx, dy) in enumerate(order):
            x, y = start.x + dx, start.y + dy
            logger.info(
                "Consensus background: position %d/%d at (%.1f, %.1f) um",
                i + 1,
                len(order),
                x,
                y,
            )
            hardware.move_to_position(Position(x, y))
            folder = work / f"pos_{i:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            results.append(collect(str(folder)))
            folders.append(folder)
            stage_xy.append((round(x, 1), round(y, 1)))

        reference = results[-1]
        summary = _write_consensus(folders, results, Path(output_folder), logger)
        summary.update(
            {
                "positions_requested": positions,
                "spacing_um": float(spacing_um),
                "positions_um": [stage_xy[i] for i in summary.pop("used_index")],
                "dropped_um": [stage_xy[i] for i in summary.pop("dropped_index")],
            }
        )
        reference = dict(reference)
        reference["consensus"] = summary
        record = dict(summary, written=time.strftime("%Y-%m-%dT%H:%M:%S"))
        (Path(output_folder) / RECORD_FILE).write_text(json.dumps(record, indent=1))
        logger.info(
            "Consensus background: %d of %d positions used, dropped %s, deviations %s",
            len(summary["positions_um"]),
            len(order),
            summary["dropped_um"] or "none",
            summary["deviation_by_position"],
        )
        shutil.rmtree(work, ignore_errors=True)
        return reference
    except Exception:
        logger.error("Consensus background failed; the per-position images are kept in %s", work)
        raise
    finally:
        # Back to the operator's spot whatever happened.
        try:
            hardware.move_to_position(Position(start.x, start.y))
        except Exception as e:  # noqa: BLE001 -- the original error matters more
            logger.warning("Could not return the stage to the background spot: %s", e)


def _write_consensus(folders: List[Path], results: List[Dict], output: Path, logger) -> Dict:
    """Combines each image file across the position folders and writes it to ``output``.

    The last folder is the reference (the operator's spot): every TIFF there is combined with the
    same-named files of the other folders, after scaling each to the reference exposure, and every
    other file there is copied as is.
    """
    ref_folder = folders[-1]
    ref_exposures = results[-1].get("final_exposures") or {}
    images = sorted(p.relative_to(ref_folder) for p in ref_folder.rglob("*.tif"))
    if not images:
        raise RuntimeError(f"The background collection wrote no images in {ref_folder}")

    # Per position, its frames for every image (None where missing), scaled to the reference.
    per_image: Dict[Path, List[Optional[np.ndarray]]] = {}
    for rel in images:
        frames = []
        for folder, result in zip(folders, results):
            path = folder / rel
            if not path.exists():
                frames.append(None)
                continue
            frame = tifffile.imread(str(path))
            exp = _exposure_for(rel, result.get("final_exposures") or {})
            ref = _exposure_for(rel, ref_exposures)
            frames.append(scale_to_exposure(frame, exp, ref) if exp and ref else frame)
        per_image[rel] = frames

    # A position is dropped when, over all its images, it disagrees with the rest much more than
    # the others do (a tissue edge or the label rather than clear glass).
    n = len(folders)
    dev_sum = np.zeros(n)
    dev_count = np.zeros(n)
    for frames in per_image.values():
        present = [i for i, f in enumerate(frames) if f is not None]
        if len(present) < 2:
            continue
        res = consensus_background([frames[i] for i in present])
        for i, d in zip(present, res.deviations):
            dev_sum[i] += d
            dev_count[i] += 1
    deviation = [float(dev_sum[i] / dev_count[i]) if dev_count[i] else 0.0 for i in range(n)]
    dropped = find_outliers(deviation)
    if n - len(dropped) < MIN_POSITIONS_AFTER_DROP:
        logger.warning(
            "Consensus background: positions %s disagree with the rest, but dropping them would "
            "leave fewer than %d; all positions are kept",
            dropped,
            MIN_POSITIONS_AFTER_DROP,
        )
        dropped = []
    used = [i for i in range(n) if i not in dropped]

    pixel_size = None
    for rel, frames in per_image.items():
        chosen = [frames[i] for i in used if frames[i] is not None]
        target = output / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        image = consensus_background(chosen).image if len(chosen) >= 2 else frames[-1]
        if pixel_size is None:
            pixel_size = _pixel_size(ref_folder / rel)
            if pixel_size is None:
                logger.warning(
                    "Consensus background: %s records no pixel size; the consensus images "
                    "are written without one",
                    ref_folder / rel,
                )
        ome_tiff_writer(filename=str(target), pixel_size_um=pixel_size, data=image)
    for p in ref_folder.rglob("*"):
        if p.is_file() and p.suffix.lower() != ".tif":
            target = output / p.relative_to(ref_folder)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
    return {
        "method": "median",
        "used_index": used,
        "dropped_index": dropped,
        "deviation_by_position": [round(d, 5) for d in deviation],
    }


def _exposure_for(rel: Path, exposures: Dict) -> Optional[float]:
    """The exposure (ms) the collection reported for an image file: by angle, channel or alone."""
    if not exposures:
        return None
    stem = rel.stem
    if stem in exposures:
        return float(exposures[stem])
    try:
        angle = float(stem)
        for k, v in exposures.items():
            try:
                if float(k) == angle:
                    return float(v)
            except (TypeError, ValueError):
                continue
    except ValueError:
        pass
    if stem == "background" and len(exposures) == 1:
        return float(next(iter(exposures.values())))
    return None


def _pixel_size(path: Path) -> Optional[float]:
    """The pixel size, in micrometers, a background image records, else None.

    Reads what ome_tiff_writer writes (XResolution in pixels per centimeter), or an OME-XML
    PhysicalSizeX when the file has one.
    """
    try:
        with tifffile.TiffFile(str(path)) as tf:
            ome = tf.ome_metadata or ""
            tags = tf.pages[0].tags
            resolution = tags.get("XResolution")
            unit = tags.get("ResolutionUnit")
            per_cm = None
            if resolution is not None and unit is not None and int(unit.value) == 3:
                numerator, denominator = resolution.value
                if numerator > 0 and denominator > 0:
                    per_cm = numerator / denominator
        marker = 'PhysicalSizeX="'
        if marker in ome:
            return float(ome.split(marker, 1)[1].split('"', 1)[0])
        if per_cm:
            return 1e4 / per_cm
    except Exception:  # noqa: BLE001 -- a missing size only affects the metadata
        return None
    return None
