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

"""Test GPU support detection and fallback paths for spatial transforms."""

from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import torch
from parameterized import parameterized

import monai.transforms.spatial.array as spatial_array
from monai.config import USE_COMPILED
from monai.transforms import Resample
from monai.transforms.spatial.functional import _compiled_unsupported
from monai.utils.rocm import _missing_target, rocm_target_supported


def _get_max_cc() -> int:
    """Return the max compute capability (major*100+minor) the _C extension was compiled for,
    or 0 if the extension is not available (no build info)."""
    try:
        from monai._C import max_compute_capability

        return int(max_compute_capability())
    except (ImportError, AttributeError):
        return 0


def _get_rocm_archs() -> list[str]:
    """Return the ROCm GPU targets the _C extension was compiled for, or [] if unknown."""
    try:
        from monai._C import rocm_arch_list

        return [arch for arch in rocm_arch_list().split(",") if arch]
    except (ImportError, AttributeError):
        return []


def _has_sm120_support() -> bool:
    """Return True if the compiled _C extension includes sm_120 (cc 12.0) support."""
    return _get_max_cc() >= 1200


class _UncachedTargetCheck(unittest.TestCase):
    """The ROCm target check is cached per device; drop it around tests that mock the device or the build."""

    def setUp(self):
        _missing_target.cache_clear()
        self.addCleanup(_missing_target.cache_clear)


class TestCompiledUnsupported(_UncachedTargetCheck):
    """Test _compiled_unsupported device detection."""

    def test_cpu_device_always_supported(self):
        """CPU devices should never be marked unsupported."""
        device = torch.device("cpu")
        self.assertFalse(_compiled_unsupported(device))

    @unittest.skipIf(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_device_detection(self):
        """Verify CUDA compute capability detection against compiled arch list."""
        device = torch.device("cuda:0")
        cc = torch.cuda.get_device_properties(device)
        device_cc = cc.major * 100 + cc.minor
        max_cc = _get_max_cc()
        if torch.version.hip is not None:
            # ROCm compares the device's GPU target with the targets _C was compiled for
            archs = _get_rocm_archs()
            expected = bool(archs) and not rocm_target_supported(cc.gcnArchName, archs)
        elif max_cc == 0:
            # No build info — rely on heuristic
            expected = cc.major >= 12
        else:
            expected = device_cc > max_cc
        self.assertEqual(_compiled_unsupported(device), expected)

    def test_compiled_unsupported_return_type(self):
        """Verify return type is bool."""
        device = torch.device("cpu")
        result = _compiled_unsupported(device)
        self.assertIsInstance(result, bool)


class TestResampleFallback(_UncachedTargetCheck):
    """Test Resample fallback behavior on unsupported devices."""

    def test_resample_compilation_flag_respected(self):
        """Verify _compiled_unsupported compares device CC against compiled arch list."""
        mock_props = MagicMock()
        cuda_device = torch.device("cuda:0")

        max_cc = _get_max_cc()
        archs = _get_rocm_archs()
        if torch.version.hip is not None:
            # ROCm: the gfx version in major/minor is ignored, only the GPU target counts
            for major in (9, 11, 12, 13):
                mock_props.major = major
                mock_props.minor = 0
                mock_props.gcnArchName = archs[0] if archs else "gfx942:sramecc+:xnack-"
                _missing_target.cache_clear()
                with patch("torch.cuda.get_device_properties", return_value=mock_props):
                    self.assertFalse(_compiled_unsupported(cuda_device))
            if archs:
                mock_props.gcnArchName = "gfx_not_compiled"
                _missing_target.cache_clear()
                with patch("torch.cuda.get_device_properties", return_value=mock_props):
                    self.assertTrue(_compiled_unsupported(cuda_device))
        elif max_cc == 0:
            # No build info — use old heuristic
            mock_props.major = 12  # Blackwell
            with patch("torch.cuda.get_device_properties", return_value=mock_props):
                self.assertTrue(_compiled_unsupported(cuda_device))

            mock_props.major = 9  # Hopper
            with patch("torch.cuda.get_device_properties", return_value=mock_props):
                self.assertFalse(_compiled_unsupported(cuda_device))
        else:
            # With build info: device_cc > max_cc means unsupported
            mock_props.major = max_cc // 100
            mock_props.minor = max_cc % 100
            with patch("torch.cuda.get_device_properties", return_value=mock_props):
                self.assertFalse(_compiled_unsupported(cuda_device))

            mock_props.major = max_cc // 100 + 2  # beyond compiled range
            with patch("torch.cuda.get_device_properties", return_value=mock_props):
                self.assertTrue(_compiled_unsupported(cuda_device))

    def test_compiled_unsupported_logic(self):
        """Test that unsupported devices are correctly detected."""
        cpu_device = torch.device("cpu")
        self.assertFalse(_compiled_unsupported(cpu_device))

        cuda_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if cuda_device.type == "cuda":
            cc = torch.cuda.get_device_properties(cuda_device)
            device_cc = cc.major * 100 + cc.minor
            max_cc = _get_max_cc()
            if torch.version.hip is not None:
                archs = _get_rocm_archs()
                expected = bool(archs) and not rocm_target_supported(cc.gcnArchName, archs)
            elif max_cc == 0:
                expected = cc.major >= 12
            else:
                expected = device_cc > max_cc
            self.assertEqual(_compiled_unsupported(cuda_device), expected)


def _fake_compiled_module(arch_list):
    """A stand-in for ``monai._C`` that reports ``arch_list`` as its compiled ROCm GPU targets."""
    module = types.ModuleType("monai._C")
    if arch_list is not None:
        module.rocm_arch_list = lambda: arch_list  # type: ignore[attr-defined]
    return module


ROCM_TARGET_CASES = [
    ("same_target", "gfx942:sramecc+:xnack-", "gfx942", True),
    ("other_target", "gfx942:sramecc+:xnack-", "gfx90a", False),
    ("one_of_several", "gfx942:sramecc+:xnack-", "gfx90a,gfx942,gfx1100", True),
    ("not_a_prefix_match", "gfx1200", "gfx1201,gfx120", False),
    ("matching_features", "gfx942:sramecc+:xnack-", "gfx942:sramecc+:xnack-", True),
    ("unnamed_feature_is_any", "gfx942:sramecc+:xnack-", "gfx942:sramecc+", True),
    ("feature_mismatch", "gfx942:sramecc+:xnack-", "gfx942:xnack+", False),
    ("feature_not_on_device", "gfx1100", "gfx1100:xnack+", False),
    ("generic_covers_device", "gfx942:sramecc+:xnack-", "gfx9-4-generic", True),
    ("generic_covers_gfx950", "gfx950:sramecc+:xnack-", "gfx9-4-generic:xnack-", True),
    ("generic_feature_mismatch", "gfx950:sramecc+:xnack+", "gfx9-4-generic:xnack-", False),
    ("generic_other_family", "gfx90a:sramecc+:xnack-", "gfx9-4-generic", False),
    ("generic_gfx11", "gfx1151", "gfx11-generic", True),
    ("generic_gfx12", "gfx1201", "gfx12-generic", True),
    ("unknown_generic", "gfx942:sramecc+:xnack-", "gfx99-generic", False),
]


class TestRocmCompiledTargets(_UncachedTargetCheck):
    """Test the ROCm GPU target check with a mocked list of compiled targets; runs without a GPU."""

    def _unsupported(self, device_arch, arch_list):
        props = MagicMock()
        props.gcnArchName = device_arch
        props.major, props.minor = 12, 0  # a gfx version, which the ROCm check must ignore
        _missing_target.cache_clear()
        with (
            patch("torch.version.hip", "7.0"),
            patch("torch.cuda.get_device_properties", return_value=props),
            patch.dict(sys.modules, {"monai._C": _fake_compiled_module(arch_list)}),
        ):
            return _compiled_unsupported(torch.device("cuda:0"))

    @parameterized.expand(ROCM_TARGET_CASES)
    def test_target_match(self, _, device_arch, arch_list, supported):
        self.assertEqual(rocm_target_supported(device_arch, arch_list.split(",")), supported)
        self.assertEqual(self._unsupported(device_arch, arch_list), not supported)

    def test_no_recorded_targets(self):
        """A build that recorded no targets keeps the compiled path."""
        self.assertFalse(self._unsupported("gfx942:sramecc+:xnack-", ""))
        self.assertFalse(self._unsupported("gfx942:sramecc+:xnack-", None))

    def test_cpu_device(self):
        with patch("torch.version.hip", "7.0"), patch.dict(sys.modules, {"monai._C": _fake_compiled_module("gfx90a")}):
            self.assertFalse(_compiled_unsupported(torch.device("cpu")))

    def test_cuda_ignores_rocm_targets(self):
        """On CUDA the ROCm target list is never consulted."""
        props = MagicMock()
        props.major, props.minor = 9, 0
        module = _fake_compiled_module(None)
        module.max_compute_capability = lambda: 900  # type: ignore[attr-defined]
        module.rocm_arch_list = MagicMock(side_effect=AssertionError("ROCm target list read on CUDA"))  # type: ignore
        with (
            patch("torch.version.hip", None),
            patch("torch.cuda.get_device_properties", return_value=props),
            patch.dict(sys.modules, {"monai._C": module}),
        ):
            self.assertFalse(_compiled_unsupported(torch.device("cuda:0")))
        module.rocm_arch_list.assert_not_called()

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.version.hip is not None and USE_COMPILED, "requires ROCm and monai._C"
    )
    def test_resample_falls_back_on_missing_target(self):
        """A device whose target is not compiled resamples with grid_sample and matches the native result."""
        torch.manual_seed(0)
        img = torch.rand(1, 16, 20, device="cuda:0")
        ys, xs = torch.meshgrid(torch.arange(16.0) - 7.5, torch.arange(20.0) - 9.5, indexing="ij")
        grid = (torch.stack([ys, xs]) * 0.9 + 0.3).to("cuda:0")
        resample = Resample(mode="bilinear", padding_mode="zeros")
        with patch.object(spatial_array, "USE_COMPILED", False):
            native = resample(img, grid)
        _missing_target.cache_clear()
        with (
            patch.dict(sys.modules, {"monai._C": _fake_compiled_module("gfx_not_compiled")}),
            patch.object(spatial_array, "grid_pull", side_effect=AssertionError("compiled path taken")),
            patch("torch.nn.functional.grid_sample", wraps=torch.nn.functional.grid_sample) as grid_sample,
        ):
            fallback = resample(img, grid)
        self.assertEqual(grid_sample.call_count, 1)
        torch.testing.assert_close(fallback, native)
        _missing_target.cache_clear()
        if _get_rocm_archs() and not _compiled_unsupported(img.device):
            # the build has code for this device: the compiled path runs and agrees with grid_sample
            with patch.object(spatial_array, "grid_pull", wraps=spatial_array.grid_pull) as grid_pull:
                compiled = resample(img, grid)
            self.assertEqual(grid_pull.call_count, 1)
            torch.testing.assert_close(compiled, native, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
