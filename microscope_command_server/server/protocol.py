from enum import Enum

TCP_PORT = 5000  # Default port number for the server, can be changed as needed
END_MARKER = "ENDOFSTR"


class Command(Enum):
    GETXY = b"getxy___"
    GETZ = b"getz____"
    MOVEZ = b"move_z__"
    GETR = b"getr____"
    MOVER = b"move_r__"
    MOVE = b"move____"
    ACQUIRE = b"acquire_"
    SHUTDOWN = b"shutdown"
    DISCONNECT = b"quitclnt"
    FOV = b"getfov__"


## CMD echo | set /p="shutdown" | ncat.exe 127.0.0.1 5000

for command in Command:
    if len(command.value) != 8:
        raise ValueError(f"Command {command.name} must be exactly 8 bytes long.")
    if not isinstance(command.value, bytes):
        raise TypeError(f"Command {command.name} must be of type bytes.")


# Extend the Command enum with new commands
class ExtendedCommand:
    """Extended commands for enhanced acquisition control."""

    # Existing commands from Command enum
    GETXY = Command.GETXY.value
    GETZ = Command.GETZ.value
    MOVEZ = Command.MOVEZ.value
    MOVE = Command.MOVE.value
    GETR = Command.GETR.value
    MOVER = Command.MOVER.value
    SHUTDOWN = Command.SHUTDOWN.value
    DISCONNECT = Command.DISCONNECT.value
    GETFOV = Command.FOV.value
    ACQUIRE = Command.ACQUIRE.value

    # New commands (8 bytes each)
    CONFIG = b"config__"  # Set microscope configuration file (CRITICAL - must be first command)
    RECONFG = b"reconfg_"  # Re-read YAML configs from disk (after calibration writes)
    STATUS = b"status__"  # Get acquisition status
    PROGRESS = b"progress"  # Get acquisition progress
    CANCEL = b"cancel__"  # Cancel acquisition
    BGACQUIRE = b"bgacquir"  # Acquire background images
    POLCAL = b"polcal__"  # Calibrate polarizer rotation stage
    TESTAF = b"testaf__"  # Test standard autofocus at current position
    TESTADAF = b"testadaf"  # Test adaptive autofocus at current position
    TESTAFV = b"testafv_"  # Test autofocus validation (sweep + recovery from defocus)
    REQMANF = b"reqmanf_"  # Check if manual focus is requested
    ACKMF = b"ackmf___"  # Acknowledge manual focus - retry autofocus
    SKIPAF = b"skipaf__"  # Skip autofocus retry - use current focus
    REQHWER = b"reqhwer_"  # Check if hardware error recovery is requested
    ACKHWER = b"ackhwer_"  # Acknowledge hardware error - retry/skip/cancel
    REQTWARN = b"reqtwarn"  # Check if a time-lapse "falling behind" warning is pending
    REQFINSH = b"reqfinsh"  # Check if the run is done with the microscope (disk-only finishing)
    REQSAT = b"reqsat__"  # Check if a saturation continue/cancel decision is pending
    ACKSAT = b"acksat__"  # Acknowledge saturation prompt - continue/cancel
    AFBENCH = b"afbench_"  # Run autofocus parameter benchmark
    SNAP = b"snap____"  # Simple snap with fixed exposure (no adaptive)
    ZSTACK = b"zstack__"  # Z-stack acquisition at current XY (multi-Z, single tile)
    TLAPSE = b"tlapse__"  # Time-lapse acquisition at current position (repeat over time)
    SIFTAL = b"siftal__"  # SIFT auto-alignment: snap + match against WSI region file
    SIFTIM = b"siftim__"  # SIFT image-vs-image: match two on-disk image files (no camera snap)
    FLATFIT = b"flatfit_"  # Start fitting a BaSiC flat-field profile from a folder of tiles
    FLATPOLL = b"flatpoll"  # How the flat-field fit is going

    # PPM Testing Commands (for QPSC menu integration)
    PPMSENS = b"ppmsens_"  # PPM Rotation Sensitivity Test
    PPMBIREF = b"ppmbiref"  # PPM Birefringence Maximization Test
    SBCALIB = b"sbcalib_"  # Sunburst Calibration for hue-to-angle mapping
    LCCALIB = b"lccalib_"  # LC-PolScope liquid-crystal voltage/retardance calibration
    # LC-PolScope voltage sweep: measure each crystal's own voltage-to-retardance
    # curve from fringes, bypassing the adapter's waves-to-volts table. Same
    # framing as LCCALIB (flags, STARTED / PROGRESS / SUCCESS:<json> / FAILED).
    LCSWEEP = b"lcsweep_"
    # LC-PolScope readiness: camera settings and their problems, and the LC
    # adapter's wavelength against the reconstruction's. No payload. Reply:
    # 4-byte big-endian length + that many UTF-8 bytes of JSON.
    LCREADY = b"lcready_"
    # LC-PolScope state signal: apply every state at ONE exposure, snap each, and
    # report per-state brightness against full scale plus a suggested exposure.
    # Payload: 32-byte profile name (null-padded UTF-8) + 8-byte big-endian
    # double exposure_ms (<= 0: camera's current) + 8-byte double target
    # fraction of full scale (<= 0: default 0.75). Reply as LCREADY.
    LCSIGNAL = b"lcsignal"

    # Read or apply one Micro-Manager ConfigGroup preset (QPSC keeps MM's objective
    # preset in step with the objective chosen in QPSC). Request and reply are a
    # 4-byte big-endian length + UTF-8 JSON; see server/handlers/presets.py.
    MMPRESET = b"mmpreset"
    HWSTAT = b"hwstat__"  # Which part of the microscope is not answering (JSON)
    # Dark frame with the light blocked by hand: snap N frames, save their mean and statistics.
    # Request and reply are a 4-byte big-endian length + UTF-8 JSON; see handlers/dark_frame.py.
    DARKFRM = b"darkfrm_"

    # ---- JAI-Specific: White Balance Calibration Commands ----
    # These commands require a JAI trilinear color camera with per-channel
    # exposure and gain control. They use the JAIWhiteBalanceCalibrator from
    # microscope_control.jai to iteratively converge on target intensity.
    # Non-JAI cameras should use software white balance (see pipeline.py).
    WBCALIBR = b"wbcalibr"  # White Balance Calibration for JAI camera (legacy)
    WBSIMPLE = b"wbsimple"  # Simple WB at single exposure (JAI per-channel)
    WBPPM = b"wbppm___"  # PPM WB at 4 polarizer angles (JAI per-channel)

    # ---- JAI-Specific: Camera Control Commands (Camera Control dialog) ----
    # Per-channel (count>=3) paths require JAI. Unified (count=1) paths for
    # SETEXP use generic hardware.set_exposure(), but SETGAIN unified path
    # still uses JAI's set_unified_gain(). GETMODE/SETMODE are JAI-only.
    GETCAM = b"getcam__"  # Get camera name from Core (generic)
    GETMODE = b"getmode_"  # Get exposure/gain mode flags (JAI: individual vs unified)
    SETMODE = b"setmode_"  # Set exposure/gain mode flags (JAI-only, 2-byte payload)
    GETEXP = b"getexp__"  # Get exposure values (unified or JAI per-channel RGB)
    SETEXP = b"setexp__"  # Set exposure (count=1: generic, count>=3: JAI per-channel)
    GETGAIN = b"getgain_"  # Get gain values (unified or JAI per-channel RGB)
    SETGAIN = b"setgain_"  # Set gain (count=1: JAI unified, count>=3: JAI per-channel)
    SETCAM = b"setcam__"  # Compound: set mode + exposures + gains atomically (1 round-trip)

    # Binning (Camera Control v2 phase 1)
    GETBIN = (
        b"getbin__"  # Get current + available binning factors (response: count + ints + current)
    )
    SETBIN = b"setbin__"  # Set binning factor (1-byte unsigned payload)

    # Capabilities (Camera Control v2 phase 2)
    # Single round-trip query that returns everything Camera Control v2
    # needs to render. Optional 32-byte payload: profile name to scope the
    # answer (e.g. "if I were to apply Brightfield_10x, what controls?");
    # empty payload returns the current state.
    # Response: 4-byte big-endian length + UTF-8 JSON blob.
    GETCAP = b"getcap__"

    # NOTE: SETWBMD (camera WB mode control) was removed -- JAI hardware AWB
    # cannot be reliably controlled through Pycromanager. Set AWB manually in
    # MicroManager's Device Property Browser.

    # Live Mode Control Commands
    GETLIVE = b"getlive_"  # Check if live mode is currently running
    SETLIVE = b"setlive_"  # Set live mode on (1) or off (0)

    # Noise measurement
    GETNOISE = b"getnoise"  # Get per-channel noise stats (multi-frame temporal analysis)
    NOISCHAR = b"noischar"  # JAI noise characterization across gain/exposure grid

    # Pixel size query
    GETPXSZ = b"getpxsz_"  # Get MicroManager pixel size (um/pixel)

    # Live Viewer Commands (core-level, bypasses MM studio/live window)
    GETFRAME = b"getframe"  # Get latest frame from MM circular buffer
    # Latest frame with server-side flat-field correction applied. Same wire
    # format as GETFRAME on success; replies with a textual FAILED:<reason>
    # payload when correction cannot be applied (e.g. no background folder,
    # missing per-angle file, shape mismatch).
    CORRECTFRAME = b"crctfram"
    STRTSEQ = b"strtseq_"  # Start continuous sequence acquisition (core-level)
    STOPSEQ = b"stopseq_"  # Stop continuous sequence acquisition (core-level)

    # 3D Position Commands (voxel support)
    GETXYZ = b"getxyz__"  # Get XYZ position as single command
    MOVEXYZ = b"movexyz_"  # Move to XYZ position as single command

    # Sweep Focus Commands
    MOVZNW = b"movznw__"  # Move Z non-blocking (no wait_for_device) - for sweep focus
    GETZF = b"getzf___"  # Get Z position only (fast, no X/Y read) - for sweep focus

    # Z-stage diagnostic probe (one-shot characterization run)
    PROBEZ = b"probez__"  # Run Z-stage timing/streaming probe, log results

    # Setup-wizard probe: discover the focus stage's speed property,
    # parse its allowed values, time-verify with a 1-um round-trip,
    # and recommend slow_speed_value / slow_speed_um_per_s /
    # normal_speed_value to write into config_<scope>.yml.
    PRBSAFZ = b"prbsafz_"  # Probe Stage Autofocus -- wizard time

    # Streaming autofocus -- continuous-Z autofocus via streamed frames
    # during non-blocking stage motion. Replaces the stepped sweep
    # drift check on calibrated hardware.
    STRMAFZ = b"strmafz_"  # Streaming autofocus scan
    # Cancel an in-progress STRMAFZ scan. Sent on the client's AUXILIARY
    # socket (the primary is blocked running STRMAFZ). Response: 'ACK'.
    ABORTAF = b"abortaf_"  # Abort streaming autofocus scan
    # Autofocus events (start, each scored Z, result) after a sequence number, for
    # the operator's display. Payload: 8-byte big-endian last-seen sequence number.
    # Reply: 4-byte big-endian length + UTF-8 JSON. Either socket. See af_events.py.
    AFTRACE = b"aftrace_"
    # Move the stage until the camera is looking at tissue, so a focus scan has
    # something to find. Pure XY -- it never touches Z or the exposure, and the
    # caller orders it itself: MOVE -> FINDTISS -> STRMAFZ. Exists because a
    # multi-slide batch's first predicted landmark lands a median 613 um off
    # (worst 1507), often on blank glass. See handlers/find_tissue.py.
    FINDTISS = b"findtiss"  # Search XY for tissue before autofocus
    RPDSCAN = b"rpdscan_"  # Rapid scan -- fast tiled brightfield, no AF, no Z

    # Illumination & Profile Commands
    GETILLM = b"getillm_"  # Get illumination state (power, range, on/off)
    SETILLM = b"setillm_"  # Set illumination power (4-byte float)
    # Per-device illumination set: drives a NAMED source (not whichever one
    # the active profile selected). Lets the Live Viewer / Camera Control
    # tune any declared source -- DiaLamp, Lumencor, Pockels cell, etc. --
    # without having to APPLYPR to that source's profile first. Vendor-
    # agnostic: server walks every modality, builds the Illumination via
    # _build_illumination_from_config, finds the device-name match.
    # Payload: 32-byte device name (null-padded UTF-8) + 4-byte big-endian float.
    SETILLMD = b"setilmd_"
    # Generic Micro-Manager set_property: write any (device, property, value)
    # without going through an Illumination object or a profile. Used by the
    # Live Viewer's per-channel intensity spinner so a fluorescence channel's
    # intensity_property (e.g. DLED.Intensity-385nm) can be tuned in real time
    # without a full APPLYCH round-trip. Vendor-agnostic.
    # Payload: 32-byte device + 32-byte property + 64-byte value (all
    # null-padded UTF-8). Total 128 bytes.
    SETPROP = b"setprop_"
    # Ask Micro-Manager what range it will accept for a numeric property, so a
    # UI spinner can be bounded by the hardware instead of a guessed maximum.
    # Payload: 32-byte device + 32-byte property (null-padded UTF-8), 64 total.
    # Reply: 9 bytes = 1 availability byte + two big-endian floats (low, high).
    # 0x00 means "no numeric limits" (discrete property, unknown device, or a
    # Core that cannot answer) and the two floats are 0.
    GETPROPL = b"getpropl"
    APPLYPR = b"applypr_"  # Apply acquisition profile (calls apply_mode_setup)
    # Change the objective on a motorized turret: retract Z, turn the turret, return Z by
    # the focus offsets or stay retracted. Text message --objective <id>
    # [--pause-for-medium] [--medium-confirmed] ENDOFSTR; replies SUCCESS:<json>,
    # MEDIUM:<json> or FAILED:<refused|moved|busy>: <message>. See handlers/objective.py.
    OBJSWAP = b"objswap_"
    # Apply a single channel from a profile's channel library: cube + light
    # source switch + per-channel intensity property write + exposure. Used
    # by Live Viewer's per-channel preview radios. Empty channel id deactivates
    # all illumination for the profile's modality.
    # Payload: 32-byte profile name + 32-byte channel id (null-padded UTF-8).
    APPLYCH = b"applych_"

    # Diagnostics
    # Fetch the tail of the current session log for the QuPath in-app bug
    # reporter. Reply: 4-byte big-endian length + that many UTF-8 bytes
    # (head = version banner, plus the recent tail); length 0 means no log.
    GETLOG = b"getlog__"
