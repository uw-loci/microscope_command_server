"""DARKFRM: average camera frames taken with the light blocked by hand, and save them.

For a microscope without a lamp or shutter the software can switch: the operator blocks the
light (lamp off, or the light path covered), then asks for this. The server snaps the frames at
the given exposure, restores the exposure, and writes the mean frame and its statistics.

Request: 4-byte big-endian length + UTF-8 JSON
    {"output": folder, "exposure_ms": float (<= 0: the camera's current),
     "frames": int, "label": str (how the light was blocked, e.g. "lamp_off", "covered"),
     "note": str (optional, kept in the JSON)}
Reply: 4-byte big-endian length + UTF-8 JSON: the statistics written beside the image
    (see ``measure_dark_frame``), or {"error": reason}.

Refused while an acquisition runs.
"""

import json
import logging
import re
import struct
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

MAX_FRAMES = 200


def _safe_label(label: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_]+", "_", (label or "dark").strip().lower()).strip("_")
    return cleaned or "dark"


def measure_dark_frame(
    hardware, output_folder, exposure_ms, frames, label, stamp=None, note=None
) -> dict:
    """Snap ``frames`` frames at ``exposure_ms`` and write their mean as float32 TIFF plus JSON.

    Args:
        hardware: object with snap_image(), get_exposure() and set_exposure(ms)
        output_folder: folder for ``dark_<label>_<stamp>.tif`` and ``.json``
        exposure_ms: exposure for the frames; None or <= 0 keeps the camera's current one
        frames: number of frames, 1 to MAX_FRAMES
        label: how the light was blocked, kept in the file name and the JSON
        stamp: time stamp for the file names (default: now)
        note: free text kept in the JSON

    Returns:
        The statistics written to the JSON. Counts are camera counts; ``temporal_noise`` is the
        mean over pixels of each pixel's standard deviation across the frames.
    """
    n = int(frames)
    if n < 1 or n > MAX_FRAMES:
        raise ValueError(f"frames must be 1 to {MAX_FRAMES}, not {frames}")
    folder = Path(output_folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"dark_{_safe_label(label)}_{stamp or time.strftime('%Y%m%d_%H%M%S')}"

    previous = None
    if exposure_ms is not None and float(exposure_ms) > 0:
        previous = float(hardware.get_exposure())
        hardware.set_exposure(float(exposure_ms))
    try:
        used_exposure = float(hardware.get_exposure())
        total = None
        total_sq = None
        frame_means = []
        frame_max = 0.0
        dtype = None
        for _ in range(n):
            image, _meta = hardware.snap_image()
            if image is None:
                raise RuntimeError("the camera returned no image")
            dtype = str(np.asarray(image).dtype)
            f = np.asarray(image, dtype=np.float64)
            if f.ndim == 3:
                f = f.mean(axis=2)
            if total is None:
                total = np.zeros_like(f)
                total_sq = np.zeros_like(f)
            total += f
            total_sq += f * f
            frame_means.append(round(float(f.mean()), 3))
            frame_max = max(frame_max, float(f.max()))
    finally:
        if previous is not None:
            try:
                hardware.set_exposure(previous)
            except Exception as exc:
                logger.error("DARKFRM: could not restore the exposure to %g ms: %s", previous, exc)

    mean_image = total / n
    variance = np.clip(total_sq / n - mean_image * mean_image, 0.0, None)
    # Sample standard deviation per pixel across the frames.
    temporal = float(np.sqrt(variance * n / (n - 1)).mean()) if n > 1 else None

    import tifffile

    tif_path = folder / f"{name}.tif"
    tifffile.imwrite(str(tif_path), mean_image.astype(np.float32))
    stats = {
        "label": label,
        "note": note or "",
        "frames": n,
        "exposure_ms": used_exposure,
        "camera_dtype": dtype,
        "height": int(mean_image.shape[0]),
        "width": int(mean_image.shape[1]),
        "mean": round(float(mean_image.mean()), 3),
        "median": round(float(np.median(mean_image)), 3),
        "spatial_std": round(float(mean_image.std()), 3),
        "min": round(float(mean_image.min()), 3),
        "max": round(float(mean_image.max()), 3),
        "brightest_single_frame_pixel": round(frame_max, 1),
        "temporal_noise": None if temporal is None else round(temporal, 3),
        "frame_means": frame_means,
        "taken_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "image_path": str(tif_path),
    }
    json_path = folder / f"{name}.json"
    stats["json_path"] = str(json_path)
    json_path.write_text(json.dumps(stats, indent=1))
    logger.info(
        "DARKFRM: %d frames at %.1f ms (%s): mean %.2f, median %.2f, temporal noise %s -> %s",
        n,
        used_exposure,
        label,
        stats["mean"],
        stats["median"],
        stats["temporal_noise"],
        tif_path,
    )
    return stats


def _read_request(conn) -> dict:
    header = b""
    while len(header) < 4:
        more = conn.recv(4 - len(header))
        if not more:
            break
        header += more
    length = struct.unpack("!I", header)[0] if len(header) == 4 else 0
    body = b""
    while len(body) < length:
        chunk = conn.recv(length - len(body))
        if not chunk:
            break
        body += chunk
    return json.loads(body.decode("utf-8")) if length else {}


def handle_darkfrm(conn, client, hardware, settings, **kwargs):
    """Measure one dark frame (see the module docstring)."""
    try:
        request = _read_request(conn)
        thread = kwargs.get("acquisition_thread")
        if thread is not None and thread.is_alive():
            report = {"error": "an acquisition is running; no dark frame was taken"}
        elif not request.get("output"):
            report = {"error": "no output folder given"}
        else:
            report = measure_dark_frame(
                hardware,
                request["output"],
                request.get("exposure_ms"),
                request.get("frames", 20),
                str(request.get("label", "dark")),
                note=str(request.get("note", "")),
            )
    except Exception as exc:  # report, never take the socket down
        logger.error("DARKFRM failed: %s", exc)
        report = {"error": str(exc)}
    payload = json.dumps(report).encode("utf-8")
    conn.sendall(struct.pack("!I", len(payload)) + payload)
    return None
