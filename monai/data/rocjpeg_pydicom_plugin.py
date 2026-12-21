# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
A pydicom decoder plugin that decodes JPEG Baseline (8-bit) DICOM frames on AMD GPUs with rocJPEG.

rocJPEG is reached through the ``rocpyjpegdecode`` Python binding from rocPyDecode (Linux only).
Only the JPEG Baseline transfer syntax (1.2.840.10008.1.2.4.50) is handled. Every other transfer syntax
keeps pydicom's own decoders, and frames that rocJPEG does not support (for example progressive or 4:1:1
streams, images smaller than 64x64, or RGB-encoded colour) are decoded on the CPU by the plugins this
plugin displaced, with a warning naming the reason.

While registered, this plugin is the only plugin of ``JPEGBaseline8BitDecoder``, so a frame is never
silently decoded by another plugin after a GPU error: such an error is raised.
"""

from __future__ import annotations

import base64
import importlib.util
import logging
import os
import sys
import threading
import warnings
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch

from monai.utils import optional_import

pydicom_decoders, has_pydicom_decoders = optional_import("pydicom.pixels.decoders")
PI, _ = optional_import("pydicom.pixels.common", name="PhotometricInterpretation")
convert_color_space, _ = optional_import("pydicom.pixels.processing", name="convert_color_space")

_logger = logging.getLogger(__name__)

__all__ = [
    "ROCJPEG_PLUGIN_LABEL",
    "DECODER_DEPENDENCIES",
    "is_available",
    "is_rocjpeg_available",
    "rocjpeg_unavailable_reason",
    "register_as_decoder_plugin",
    "unregister_as_decoder_plugin",
]

JPEG_BASELINE_UID = "1.2.840.10008.1.2.4.50"
ROCJPEG_PLUGIN_LABEL = "rocjpeg"
DECODER_DEPENDENCIES = {JPEG_BASELINE_UID: ("rocPyDecode (rocpyjpegdecode) on Linux with a ROCm GPU",)}

# Smallest image the rocJPEG hardware decoder accepts.
_MIN_SIZE = 64
# Luma sampling factors (H, V) with 1x1 chroma that rocJPEG decodes: 4:4:4, 4:4:0, 4:2:2, 4:2:0.
_SUPPORTED_LUMA_SAMPLING = {(1, 1): "4:4:4", (1, 2): "4:4:0", (2, 1): "4:2:2", (2, 2): "4:2:0"}

# Reference streams for the per-process check, 64x64 at quality 90, encoded from the images that
# ``_reference_images`` computes: a grayscale ramp, and a colour ramp with 4:2:0 subsampling.
_REFERENCE_GRAY_JPEG = (
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMU"
    "FRUVDA8XGBYUGBIUFRT/wAALCABAAEABAREA/8QAFgABAQEAAAAAAAAAAAAAAAAABgkI/8QAGBAAAgMAAAAAAAAAAAAAAAAAAAQF"
    "ITH/2gAIAQEAAD8Aw3GrZQrjVsoVRq2UK41bKFcatlCqNWyhXGrZQrjVsonTGrZQrjVsoVxq2UKo1bKFcatlCuNWyhVGrZQrjVso"
    "nVGrZQqjVsoVxq2UK41bKFUatlCuNWyhXGrZQqjVsonVGrZQrjVsoVRq2UK41bKFcatlCqNWyhXGrZQrjVsonTGrZQrjVsoVxq2U"
    "Ko1bKFcatlCuNWyhVGrZQrjVsonVGrZQqjVsoVxq2UK41bKFUatlCuNWyhXGrZQqjVsonVGrZQrjVsoVRq2UK41bKFcatlCqNWyh"
    "XGrZQrjVsonTGrZQrjVsoVxq2UKo1bKFcatlCuNWyhVGrZQrjVso/9k="
)
_REFERENCE_YBR420_JPEG = (
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMU"
    "FRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU"
    "FBQUFBQUFBT/wAARCABAAEADASIAAhEBAxEB/8QAFwABAQEBAAAAAAAAAAAAAAAABAUHCP/EABkQAAMBAQEAAAAAAAAAAAAAAAAD"
    "BGEhMf/EABYBAQEBAAAAAAAAAAAAAAAAAAYIBf/EABgRAAIDAAAAAAAAAAAAAAAAAAAEAzFh/9oADAMBAAIRAxEAPwDldMWDkx4U"
    "ExYOTHhVs7emGmzQBMWDkx4PTFg5MeB2dvRwmzQBMXnByYsHpiwcmPA7O3o4TZoAmLByY8KCYsHJiwOzt6OE2aM5TFg5MWFBMWDk"
    "xYM529ItTZoAmPByYsHpiwcmLA7O3o4TZoAmPByYsHpjwcmLA7O3o4TZoAmPByYvOFBMeDkxYHZ29HCbNGcpiwcmLzhQTHg5MeDK"
    "dvSLU2aJ6YsHpiwemPByYsD07ejhNmgCYsHJjwemLByYsDs7ejhNmgCYsHJjwoJiwcmPA5O3o4TZozlMeDkx4UEx4OTHgznb0i1N"
    "miemPB6YsHpiwcmPA7O3o4TZoAmLzg5MWD0x4OTHgdnb0cJs0ATFg5MWFBMWDkxYHZ29HCbNH//Z"
)
# Largest differences accepted between a reference decode and the image it encodes. A CPU decoder
# (libjpeg-turbo) stays within 1 (grayscale) and 4 (colour); chroma upsampling on the GPU adds a few
# more for subsampled colour. A decoder producing wrong pixels exceeds these by far.
_REFERENCE_MAX_ABS = 16
_REFERENCE_MAX_MEAN = 3.0

# Decoding option holding the photometric interpretation of the dataset's first frame.
_ORIGINAL_PI_OPTION = "rocjpeg_original_photometric_interpretation"

_lock = threading.RLock()
_availability: dict[str, Any] = {"checked": False, "available": False, "reason": ""}
_decoders: dict[int, Any] = {}
_displaced_plugins: dict[str, Callable] = {}
_warned_reasons: set[str] = set()


def _reference_images() -> tuple[np.ndarray, np.ndarray]:
    """Return the grayscale and RGB images the reference streams were encoded from."""
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
    gray = np.clip(32 + 2 * xx + yy, 0, 255).astype(np.uint8)
    rgb = np.stack([40 + 2.5 * xx, 40 + 2.5 * yy, 200 - 0.75 * (xx + yy)], -1).astype(np.uint8)
    return gray, rgb


def _set_va_driver_path() -> None:
    """
    Point libva at the VA driver of the pip-installed ROCm SDK when it cannot find it by itself.

    The ``rocm-sdk-core`` package carries the SDK's bundled VA driver library, but the
    ``radeonsi_drv_video.so`` name libva looks for exists only in the matching ``rocm-sdk-devel``
    tree. Without it, rocJPEG fails to initialize. The variable is set only when it is unset, the SDK
    providing rocJPEG lacks the driver name, and the devel package of the same SDK version has it, so
    the driver loaded is the one shipped with that SDK.
    """
    if os.environ.get("LIBVA_DRIVERS_PATH"):
        return
    try:
        import rocm_sdk

        core_dir = Path(rocm_sdk.find_libraries("rocjpeg")[0]).parent / "rocm_sysdeps" / "lib"
        if (core_dir / "radeonsi_drv_video.so").exists():
            return
        spec = importlib.util.find_spec("_rocm_sdk_devel")
        if spec is None or not spec.submodule_search_locations:
            return
        if metadata.version("rocm-sdk-devel") != metadata.version("rocm-sdk-core"):
            return
        devel_dir = Path(next(iter(spec.submodule_search_locations))) / "lib" / "rocm_sysdeps" / "lib"
        if (devel_dir / "radeonsi_drv_video.so").exists():
            os.environ["LIBVA_DRIVERS_PATH"] = str(devel_dir)
            _logger.debug(f"Set LIBVA_DRIVERS_PATH={devel_dir} for the ROCm SDK's VA driver.")
    except Exception as exc:  # pragma: no cover - environment specific
        _logger.debug(f"ROCm SDK VA driver lookup skipped: {exc}")


def _import_binding() -> Any:
    """Import the rocPyDecode JPEG binding, loading rocJPEG from a pip-installed ROCm SDK first if present."""
    try:
        import rocm_sdk

        rocm_sdk.preload_libraries("rocjpeg")
    except Exception as exc:
        _logger.debug(f"rocm_sdk did not preload rocjpeg: {exc}")
    _set_va_driver_path()
    import pyRocJpegDecode.decoder as rocjpeg_decoder

    return rocjpeg_decoder


def _get_decoder(device_id: int) -> Any:
    with _lock:
        if device_id not in _decoders:
            _decoders[device_id] = _import_binding().decoder(device_id, 0)
        return _decoders[device_id]


def _decode_on_gpu(src: bytes) -> np.ndarray:
    """Decode a JPEG stream with rocJPEG into an (H, W, 3) uint8 RGB host array."""
    device_id = torch.cuda.current_device()
    with _lock:
        _, image = _get_decoder(device_id).decode(np.frombuffer(src, dtype=np.uint8))
        return np.ascontiguousarray(image.to_numpy())


def _baseline_frame_problem(src: bytes) -> str:
    """
    Walk the JPEG markers of ``src`` and return why rocJPEG must not decode it, or ``""``.

    rocJPEG decodes 8-bit baseline (SOF0) Huffman streams with one or three components, 4:4:4, 4:4:0,
    4:2:2 or 4:2:0 sampling, at least 64x64 pixels, and a single scan. Anything else is decoded on the
    CPU. A stream without scan data can hang the hardware decoder, so a scan header, at least one byte
    of entropy-coded data and an end-of-image marker are required before rocJPEG sees it. The length of
    the entropy-coded data is not checked, so a truncated scan decodes without an error into a wrong
    image, as it does with libjpeg.
    """
    n = len(src)
    if n < 4 or src[0] != 0xFF or src[1] != 0xD8:
        return "no JPEG start-of-image marker"
    pos = 2
    frame: tuple[int, int, list[tuple[int, int, int, int]]] | None = None
    q_tables: set[int] = set()
    h_tables: set[tuple[int, int]] = set()
    scans = 0
    while True:
        if pos >= n:
            return "no end-of-image marker"
        if src[pos] != 0xFF:
            return f"malformed marker at byte {pos}"
        while pos < n and src[pos] == 0xFF:
            pos += 1
        if pos >= n:
            return "no end-of-image marker"
        marker = src[pos]
        pos += 1
        if marker == 0xD9:
            break
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:
            continue
        if pos + 2 > n:
            return "truncated marker segment"
        length = int.from_bytes(src[pos : pos + 2], "big")
        if length < 2 or pos + length > n:
            return "truncated marker segment"
        seg = src[pos + 2 : pos + length]
        pos += length
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if marker != 0xC0:
                return f"not a baseline frame (SOF{marker - 0xC0})"
            if frame is not None:
                return "more than one frame header"
            if len(seg) < 6 or len(seg) != 6 + 3 * seg[5]:
                return "malformed frame header"
            if seg[0] != 8:
                return f"{seg[0]}-bit sample precision"
            height, width = int.from_bytes(seg[1:3], "big"), int.from_bytes(seg[3:5], "big")
            comps = [(seg[i], seg[i + 1] >> 4, seg[i + 1] & 15, seg[i + 2]) for i in range(6, len(seg), 3)]
            frame = (height, width, comps)
        elif marker == 0xCC:
            return "arithmetic coding"
        elif marker == 0xDB:
            i = 0
            while i < len(seg):
                precision, table = seg[i] >> 4, seg[i] & 15
                if precision != 0:
                    return "16-bit quantization table"
                i += 65
                q_tables.add(table)
            if i != len(seg):
                return "malformed quantization table"
        elif marker == 0xC4:
            i = 0
            while i + 17 <= len(seg):
                h_tables.add((seg[i] >> 4, seg[i] & 15))
                i += 17 + sum(seg[i + 1 : i + 17])
            if i != len(seg):
                return "malformed Huffman table"
        elif marker == 0xDA:
            if frame is None:
                return "scan before frame header"
            if scans:
                return "more than one scan"
            if len(seg) < 4 or len(seg) != 4 + 2 * seg[0]:
                return "malformed scan header"
            if seg[0] != len(frame[2]):
                return "non-interleaved scan"
            frame_ids = {c[0]: c[3] for c in frame[2]}
            for i in range(1, 1 + 2 * seg[0], 2):
                if seg[i] not in frame_ids:
                    return "scan references an unknown component"
                if frame_ids[seg[i]] not in q_tables:
                    return "undefined quantization table"
                if (0, seg[i + 1] >> 4) not in h_tables or (1, seg[i + 1] & 15) not in h_tables:
                    return "undefined Huffman table"
            if seg[-3:] != b"\x00\x3f\x00":
                return "not a sequential baseline scan"
            start = pos
            while True:
                pos = src.find(b"\xff", pos)
                if pos < 0 or pos + 1 >= n:
                    return "no end-of-image marker"
                following = src[pos + 1]
                if following == 0x00 or 0xD0 <= following <= 0xD7 or following == 0xFF:
                    pos += 1 if following == 0xFF else 2
                    continue
                break
            if pos == start:
                return "empty scan"
            scans += 1
        elif marker == 0xEE and seg[:5] == b"Adobe" and len(seg) >= 12 and seg[11] == 0:
            return "Adobe RGB-encoded components"
    if frame is None:
        return "no frame header"
    if not scans:
        return "no scan data"
    height, width, comps = frame
    if height < _MIN_SIZE or width < _MIN_SIZE:
        return f"{width}x{height} is smaller than {_MIN_SIZE}x{_MIN_SIZE}"
    if len(comps) == 3:
        if any((c[1], c[2]) != (1, 1) for c in comps[1:]):
            return "unsupported chroma sampling factors"
        if (comps[0][1], comps[0][2]) not in _SUPPORTED_LUMA_SAMPLING:
            return f"unsupported chroma subsampling (luma {comps[0][1]}x{comps[0][2]})"
    elif len(comps) != 1:
        return f"{len(comps)} components"
    return ""


def _converts_to_rgb(runner: Any) -> bool:
    """
    Return ``True`` if the dataset's colour frames are to be returned as RGB.

    pydicom converts YCbCr to RGB once, after every frame is decoded, and may change the photometric
    interpretation between frames, so the interpretation seen for the first frame is kept.
    """
    original = runner.get_option(_ORIGINAL_PI_OPTION, None)
    if original is None:
        original = str(runner.photometric_interpretation)
        runner.set_option(_ORIGINAL_PI_OPTION, original)
    return (
        runner.samples_per_pixel == 3
        and original in (PI.YBR_FULL, PI.YBR_FULL_422)
        and runner.get_option("as_rgb", True)
    )


def _frame_problem(src: bytes, runner: Any) -> str:
    """Return why ``runner``'s current frame must be decoded on the CPU, or ``""``."""
    if runner.bits_stored != 8:
        return f"{runner.bits_stored}-bit samples"
    samples = runner.samples_per_pixel
    if samples == 3 and not _converts_to_rgb(runner):
        if not runner.get_option("as_rgb", True):
            return "YCbCr output requested"
        return f"photometric interpretation {runner.get_option(_ORIGINAL_PI_OPTION)}"
    if samples not in (1, 3):
        return f"{samples} samples per pixel"
    return _baseline_frame_problem(src)


def _decode_on_cpu(src: bytes, runner: Any, reason: str) -> bytes | bytearray:
    """Decode a frame with the plugins this plugin displaced, warning once per reason."""
    if reason not in _warned_reasons:
        _warned_reasons.add(reason)
        warnings.warn(f"rocJPEG: decoding a JPEG Baseline frame on the CPU ({reason}).")
    failures = []
    for name, func in _displaced_plugins.items():
        try:
            frame = func(src, runner)
        except Exception as exc:
            failures.append(f"{name}: {exc}")
            continue
        if _converts_to_rgb(runner):
            # Other frames of this dataset come back as RGB from rocJPEG, so convert this one too.
            ybr = np.frombuffer(frame, dtype=np.uint8).reshape(runner.rows, runner.columns, 3)
            frame = convert_color_space(ybr, PI.YBR_FULL, PI.RGB).tobytes()
            runner.set_option("photometric_interpretation", PI.RGB)
        return frame
    raise RuntimeError(f"No CPU decoder could decode the frame ({reason}): {'; '.join(failures) or 'none available'}")


def _decode_frame(src: bytes, runner: Any) -> bytes | bytearray:
    """pydicom decoder plugin function: return the decoded frame in ``src`` as bytes."""
    reason = _frame_problem(src, runner)
    if reason:
        return _decode_on_cpu(src, runner, reason)
    try:
        rgb = _decode_on_gpu(src)
    except Exception as exc:
        raise RuntimeError(f"rocJPEG failed to decode a JPEG Baseline frame: {exc}") from exc
    if rgb.shape[:2] != (runner.rows, runner.columns):
        raise RuntimeError(
            f"rocJPEG decoded a {rgb.shape[1]}x{rgb.shape[0]} frame, expected {runner.columns}x{runner.rows}"
        )
    if runner.samples_per_pixel == 1:
        return np.ascontiguousarray(rgb[..., 0]).tobytes()
    # rocJPEG converts YCbCr to RGB, which pydicom would otherwise do after decoding.
    runner.set_option("photometric_interpretation", PI.RGB)
    return rgb.tobytes()


def _check_reference_decodes() -> str:
    """Decode the reference streams on the GPU and return why the results are wrong, or ``""``."""
    gray, rgb = _reference_images()
    for name, stream, expected in (
        ("grayscale", _REFERENCE_GRAY_JPEG, gray),
        ("4:2:0 colour", _REFERENCE_YBR420_JPEG, rgb),
    ):
        decoded = _decode_on_gpu(base64.b64decode(stream)).astype(np.int16)
        if expected.ndim == 2:
            decoded = decoded[..., 0]
        if decoded.shape != expected.shape:
            return f"reference {name} decode has shape {decoded.shape}, expected {expected.shape}"
        diff = np.abs(decoded - expected.astype(np.int16))
        if diff.max() > _REFERENCE_MAX_ABS or diff.mean() > _REFERENCE_MAX_MEAN:
            return f"reference {name} decode differs (max {diff.max()}, mean {diff.mean():.2f})"
    return ""


def is_rocjpeg_available() -> bool:
    """
    Return ``True`` if rocJPEG can decode JPEG Baseline frames in this process.

    This needs Linux, a ROCm build of PyTorch with a GPU, the rocPyDecode JPEG binding, a decoder that
    initializes, and correct pixels from a reference decode. The result is computed once per process;
    :py:func:`rocjpeg_unavailable_reason` gives the reason when it is ``False``.
    """
    with _lock:
        if _availability["checked"]:
            return bool(_availability["available"])
        reason = ""
        if not sys.platform.startswith("linux"):
            reason = "rocJPEG decoding is supported on Linux only"
        elif not has_pydicom_decoders:
            reason = "pydicom >= 3 is not installed"
        elif torch.version.hip is None or not torch.cuda.is_available():
            reason = "no ROCm GPU is available to PyTorch"
        else:
            try:
                _import_binding()
            except Exception as exc:
                reason = f"the rocPyDecode JPEG binding (rocpyjpegdecode) could not be imported: {exc}"
            else:
                try:
                    reason = _check_reference_decodes()
                except Exception as exc:
                    reason = f"the rocJPEG decoder did not initialize: {exc}"
        _availability.update(checked=True, available=not reason, reason=reason)
        if reason:
            _logger.debug(f"rocJPEG unavailable: {reason}")
        return not reason


def rocjpeg_unavailable_reason() -> str:
    """Return why :py:func:`is_rocjpeg_available` returned ``False``, or ``""``."""
    is_rocjpeg_available()
    return str(_availability["reason"])


def is_available(uid: str) -> bool:
    """pydicom plugin hook: ``True`` if rocJPEG can decode pixel data of transfer syntax ``uid``."""
    return str(uid) == JPEG_BASELINE_UID and is_rocjpeg_available()


def register_as_decoder_plugin() -> bool:
    """
    Make rocJPEG the decoder of JPEG Baseline pixel data in pydicom.

    The plugins already registered for JPEG Baseline are set aside and used only for the frames rocJPEG
    does not support. Returns ``False`` (and changes nothing) when rocJPEG is not available.
    """
    if not is_rocjpeg_available():
        return False
    decoder = pydicom_decoders.JPEGBaseline8BitDecoder
    with _lock:
        if ROCJPEG_PLUGIN_LABEL in decoder._available:
            return True
        displaced = dict(decoder._available)
        decoder._available = {}
        try:
            decoder.add_plugin(ROCJPEG_PLUGIN_LABEL, (__name__, "_decode_frame"))
        except Exception as exc:
            _logger.debug(f"rocJPEG plugin registration failed: {exc}")
        if ROCJPEG_PLUGIN_LABEL not in decoder._available:
            decoder._available = displaced
            return False
        _displaced_plugins.clear()
        _displaced_plugins.update(displaced)
        return True


def unregister_as_decoder_plugin() -> bool:
    """Remove the rocJPEG plugin and restore the JPEG Baseline plugins it set aside."""
    if not has_pydicom_decoders:
        return False
    decoder = pydicom_decoders.JPEGBaseline8BitDecoder
    with _lock:
        if ROCJPEG_PLUGIN_LABEL not in decoder._available and ROCJPEG_PLUGIN_LABEL not in decoder._unavailable:
            return False
        decoder.remove_plugin(ROCJPEG_PLUGIN_LABEL)
        decoder._available = {**_displaced_plugins, **decoder._available}
        _displaced_plugins.clear()
        return True
