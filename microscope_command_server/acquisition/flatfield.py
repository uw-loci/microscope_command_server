"""Flat-field profile correction during acquisition.

The alternative to background images for detectors that have none. One corrector serves a run; every
acquisition path calls :meth:`FlatfieldCorrector.apply` on each raw plane, before any projection.
"""

import logging
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)


def _accepted_background_methods() -> tuple:
    """The method names microscope_imageprocessing applies to a background image."""
    from microscope_imageprocessing.correction import background

    methods = getattr(background, "BACKGROUND_CORRECTION_METHODS", None)
    if methods is None:
        logger.warning(
            "This microscope_imageprocessing does not list its background correction methods "
            "(it is older than this server); assuming 'divide' only. Update the two together."
        )
        return ("divide",)
    return tuple(methods)


def refuse_unavailable_background_method(enabled: bool, method: Optional[str]) -> None:
    """Raise ValueError when background correction is on with a method that cannot be applied.

    Args:
        enabled: whether background correction was requested for the run.
        method: the requested method name. None (the default, 'divide') and 'none' (no
            division; what LC-PolScope sends, whose background goes into the reconstruction)
            pass, as does any name microscope_imageprocessing accepts.
    """
    if not enabled or method is None or method == "none":
        return
    accepted = _accepted_background_methods()
    if method in accepted:
        return
    valid = ", ".join(repr(m) for m in accepted)
    if method == "subtract":
        message = (
            "Acquisition refused: background correction method 'subtract' was removed (it never "
            "subtracted anything, so tiles were saved uncorrected). Set "
            f"background_correction.method to {valid} in the imageprocessing configuration to "
            "divide by the background image. The camera's dark level is handled separately, by "
            "the offset of a flat-field profile."
        )
    else:
        message = (
            f"Acquisition refused: unknown background correction method {method!r}. Set "
            f"background_correction.method to {valid} in the imageprocessing configuration, or "
            "turn background correction off."
        )
    logger.error(message)
    raise ValueError(message)


class FlatfieldCorrector:
    """Applies the profiles chosen for a run, by channel.

    A missing or unusable profile warns and leaves that image uncorrected, as a missing background
    does: the run goes on.
    """

    def __init__(self, profiles: Optional[Dict[Optional[str], Any]] = None):
        self._profiles = profiles or {}
        self.clipped_pixels = 0

    @classmethod
    def load(cls, folder: Optional[str], channels: Sequence[str] = ()) -> "FlatfieldCorrector":
        """Read the profiles in a folder; no folder gives a corrector that changes nothing."""
        if not folder:
            return cls()
        try:
            from microscope_imageprocessing.correction import load_profile_set
        except ImportError as e:
            logger.warning("Flat-field profiles need a newer microscope_imageprocessing: %s", e)
            return cls()

        try:
            profiles = load_profile_set(folder, channels)
        except Exception as e:
            logger.warning("Could not read flat-field profiles in %s: %s", folder, e)
            return cls()
        if not profiles:
            logger.warning("No flat-field profile in %s; acquiring uncorrected", folder)
            return cls()
        missing = [c for c in channels if c not in profiles and None not in profiles]
        if missing:
            logger.warning(
                "No flat-field profile for %s; those stay uncorrected", ", ".join(missing)
            )
        logger.info("Flat-field profiles from %s: %s", folder, sorted(map(str, profiles)))
        return cls(profiles)

    @property
    def loaded(self) -> List[str]:
        """What is covered: channel ids, or "all" for a profile covering every image."""
        return sorted(
            "all" if key is None else key
            for key, profile in self._profiles.items()
            if profile is not None
        )

    def apply(self, image, channel_id: Optional[str] = None):
        """Correct one raw plane, returning the image unchanged when no profile covers it."""
        key = channel_id if channel_id in self._profiles else None
        profile = self._profiles.get(key)
        if profile is None:
            return image
        if image.shape != profile.flatfield.shape:
            logger.warning(
                "Flat-field profile is %s but the image is %s: it was fitted for another scan "
                "size or detector; acquiring uncorrected",
                profile.flatfield.shape,
                image.shape,
            )
            # Kept as None so this channel does not fall through to the profile for every image
            self._profiles[key] = None
            return image
        corrected, clipped = profile.apply(image)
        self.clipped_pixels += clipped
        return corrected
