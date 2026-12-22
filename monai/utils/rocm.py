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
Check that MONAI's compiled extensions have code for the ROCm GPU they are asked to run on.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from functools import cache

import torch

__all__ = ["check_requested_rocm_targets", "check_rocm_target", "missing_rocm_target", "rocm_target_supported"]

# Processors each generic ROCm target runs on (LLVM AMDGPUUsage, "Generic Processors").
# A generic target missing here is treated as not covering the device.
ROCM_GENERIC_TARGETS = {
    "gfx9-generic": ("gfx900", "gfx902", "gfx904", "gfx906", "gfx909", "gfx90c"),
    "gfx9-4-generic": ("gfx942", "gfx950"),
    "gfx10-1-generic": ("gfx1010", "gfx1011", "gfx1012", "gfx1013"),
    "gfx10-3-generic": ("gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036"),
    "gfx11-generic": (
        "gfx1100",
        "gfx1101",
        "gfx1102",
        "gfx1103",
        "gfx1150",
        "gfx1151",
        "gfx1152",
        "gfx1153",
        "gfx1154",
    ),
    "gfx11-7-generic": ("gfx1170", "gfx1171", "gfx1172"),
    "gfx12-generic": ("gfx1200", "gfx1201"),
    "gfx12-5-generic": ("gfx1250", "gfx1251", "gfx1260"),
    "gfx13-generic": ("gfx1310",),
}


def _split_target(target: str) -> tuple[str, dict[str, str]]:
    """Split a ROCm target ID such as ``gfx942:sramecc+:xnack-`` into its processor and feature settings."""
    processor, *features = target.strip().split(":")
    return processor, {f[:-1]: f[-1] for f in features if f[-1:] in ("+", "-")}


def rocm_target_supported(device_arch: str, compiled_archs: Sequence[str]) -> bool:
    """
    Return True if code compiled for one of ``compiled_archs`` can run on a device reporting ``device_arch``.

    A compiled target matches when its processor is the device's processor, or a generic target covering it,
    and every feature it names (``xnack``, ``sramecc``) has the device's setting. A feature the target does
    not name matches either setting.
    """
    device_processor, device_features = _split_target(device_arch)
    for arch in compiled_archs:
        processor, features = _split_target(arch)
        if processor != device_processor and device_processor not in ROCM_GENERIC_TARGETS.get(processor, ()):
            continue
        if all(device_features.get(name) == value for name, value in features.items()):
            return True
    return False


@cache
def _missing_target(device_index: int) -> tuple[str, str] | None:
    """Uncached part of :py:func:`missing_rocm_target`; neither the build nor the device changes in a process."""
    try:
        from monai._C import rocm_arch_list

        compiled_archs = rocm_arch_list()
    except (ImportError, AttributeError):
        return None
    if not compiled_archs:
        return None
    device_arch = torch.cuda.get_device_properties(device_index).gcnArchName
    return None if rocm_target_supported(device_arch, compiled_archs.split(",")) else (device_arch, compiled_archs)


def missing_rocm_target(device: torch.device) -> tuple[str, str] | None:
    """
    Return the GPU target of ``device`` and the targets ``monai._C`` was compiled for when none of them covers it.

    Returns None when the device is covered, when the build recorded no targets, for devices other than GPUs, and
    on builds of PyTorch other than ROCm. The result is computed once per device.
    """
    if device.type != "cuda" or torch.version.hip is None:
        return None
    return _missing_target(torch.cuda.current_device() if device.index is None else device.index)


def check_rocm_target(tensor: torch.Tensor) -> None:
    """
    Raise a RuntimeError if ``tensor`` is on a ROCm GPU that ``monai._C`` has no code for.

    The kernels do not check for launch errors: without code for the device they return an output that was never
    written, and the error surfaces at a later kernel launch. Call this before every ``monai._C`` kernel.
    """
    missing = missing_rocm_target(tensor.device)
    if missing is None:
        return
    device_arch, compiled_archs = missing
    processor = _split_target(device_arch)[0]
    raise RuntimeError(
        f"monai._C has no code for {tensor.device} ({device_arch}), it was compiled for: {compiled_archs}. "
        "Rebuild the MONAI extensions from source with this GPU's target in PYTORCH_ROCM_ARCH, for example: "
        f"PYTORCH_ROCM_ARCH={processor} BUILD_MONAI=1 pip install --no-build-isolation -e ."
    )


def check_requested_rocm_targets(name: str) -> None:
    """
    Raise a RuntimeError if ``PYTORCH_ROCM_ARCH`` leaves out the current ROCm GPU.

    PyTorch compiles an extension at run time for the targets in this variable, or for the visible GPUs when it is
    unset. Without code for the device the kernels return an output that was never written, see
    :py:func:`check_rocm_target`. Call this before compiling the extension ``name``.

    A variable holding only separators or whitespace raises too: PyTorch does not treat it as unset.
    Only GPU names can be compared with the device. A list with any other target, such as ``native`` or
    ``amdgcnspirv``, is accepted.
    """
    requested = os.environ.get("PYTORCH_ROCM_ARCH")
    if not requested or torch.version.hip is None or not torch.cuda.is_available():
        return
    # PyTorch splits the variable at spaces and semicolons, the compiler splits each part at commas
    targets = [target.strip() for target in re.split("[ ;,]", requested) if target.strip()]
    if not all(target.startswith("gfx") for target in targets):
        return
    device_index = torch.cuda.current_device()
    device_arch = torch.cuda.get_device_properties(device_index).gcnArchName
    if rocm_target_supported(device_arch, targets):
        return
    processor = _split_target(device_arch)[0]
    raise RuntimeError(
        f"The extension {name} would have no code for cuda:{device_index} ({device_arch}), PYTORCH_ROCM_ARCH requests "
        f"it for: {','.join(targets) or 'no GPU'}. Unset PYTORCH_ROCM_ARCH to compile for the visible GPUs, or add "
        f"this GPU's target to it, for example: PYTORCH_ROCM_ARCH={processor}"
    )
