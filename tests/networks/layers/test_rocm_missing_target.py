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
Test that the layers calling compiled kernels raise on a ROCm GPU the extension has no code for.

The build, the device and the kernels are mocked, so this runs without a GPU and without ``monai._C``.
"""

from __future__ import annotations

import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import torch
from parameterized import parameterized
from torch._subclasses.fake_tensor import FakeTensorMode

from monai._extensions import load_module
from monai.networks.blocks import CRF
from monai.networks.layers import (
    LLTM,
    BilateralFilter,
    GaussianMixtureModel,
    PHLFilter,
    TrainableBilateralFilter,
    TrainableJointBilateralFilter,
    filtering,
    grid_count,
    grid_grad,
    grid_pull,
    grid_push,
    simplelayers,
    spatial_transforms,
)
from monai.utils.rocm import _missing_target, check_rocm_target, missing_rocm_target


def _image(device):
    return torch.rand(1, 1, 4, 5, device=device)


def _grid(device):
    return torch.rand(1, 4, 5, 2, device=device)


def _backward(function, n_grads=1, n_saved=0, **ctx):
    """Call the ``backward`` of an autograd function by itself, as its ``forward`` raises first."""

    def call(device):
        saved = [_image(device) for _ in range(n_saved)]
        ctx_ = types.SimpleNamespace(saved_tensors=saved, needs_input_grad=(True, True), **ctx)
        return function.backward(ctx_, *[_image(device) for _ in range(n_grads)])

    return call


_MODE = {"interpolation": 1, "bound": 7}
_OPT = {"opt": (7, 1, True)}
_SIGMAS = {"ss": 5, "cs": 0.5, "fa": True}

# name, module whose _C is mocked, kernel, number of tensors the kernel returns, call
ENTRY_POINTS = [
    ("grid_pull", spatial_transforms, "grid_pull", 1, lambda d: grid_pull(_image(d), _grid(d), **_MODE)),
    ("grid_push", spatial_transforms, "grid_push", 1, lambda d: grid_push(_image(d), _grid(d), **_MODE)),
    ("grid_count", spatial_transforms, "grid_count", 1, lambda d: grid_count(_grid(d), **_MODE)),
    ("grid_grad", spatial_transforms, "grid_grad", 1, lambda d: grid_grad(_image(d), _grid(d), **_MODE)),
    ("bilateral", filtering, "bilateral_filter", 1, lambda d: BilateralFilter.apply(_image(d))),
    ("phl", filtering, "phl_filter", 1, lambda d: PHLFilter.apply(_image(d), _image(d))),
    ("crf", filtering, "phl_filter", 1, lambda d: CRF(iterations=1)(_image(d), _image(d))),
    (
        "trainable_bilateral",
        filtering,
        "tbf_forward",
        7,
        lambda d: TrainableBilateralFilter(1.0, 1.0)(_image(d).unsqueeze(-1)),
    ),
    (
        "trainable_joint_bilateral",
        filtering,
        "tjbf_forward",
        7,
        lambda d: TrainableJointBilateralFilter(1.0, 1.0)(_image(d).unsqueeze(-1), _image(d).unsqueeze(-1)),
    ),
    (
        "lltm",
        simplelayers,
        "lltm_forward",
        3,
        lambda d: LLTM(3, 2)(torch.rand(4, 3, device=d), (torch.rand(4, 2, device=d), torch.rand(4, 2, device=d))),
    ),
    (
        "grid_pull_backward",
        spatial_transforms,
        "grid_pull_backward",
        2,
        _backward(spatial_transforms._GridPull, **_OPT),
    ),
    (
        "grid_push_backward",
        spatial_transforms,
        "grid_push_backward",
        2,
        _backward(spatial_transforms._GridPush, **_OPT),
    ),
    (
        "grid_count_backward",
        spatial_transforms,
        "grid_count_backward",
        1,
        _backward(spatial_transforms._GridCount, **_OPT),
    ),
    (
        "grid_grad_backward",
        spatial_transforms,
        "grid_grad_backward",
        2,
        _backward(spatial_transforms._GridGrad, **_OPT),
    ),
    ("bilateral_backward", filtering, "bilateral_filter", 1, _backward(BilateralFilter, **_SIGMAS)),
    (
        "trainable_bilateral_backward",
        filtering,
        "tbf_backward",
        1,
        _backward(filtering.TrainableBilateralFilterFunction, n_saved=12),
    ),
    (
        "trainable_joint_bilateral_backward",
        filtering,
        "tjbf_backward",
        2,
        _backward(filtering.TrainableJointBilateralFilterFunction, n_saved=13),
    ),
    ("lltm_backward", simplelayers, "lltm_backward", 5, _backward(simplelayers.LLTMFunction, n_grads=2)),
]


class TestRocmMissingTarget(unittest.TestCase):
    """Every caller of a ``monai._C`` kernel, with the ROCm build and the device mocked."""

    def setUp(self):
        _missing_target.cache_clear()
        self.addCleanup(_missing_target.cache_clear)
        self.properties = MagicMock(return_value=MagicMock(gcnArchName="gfx942:sramecc+:xnack-"))
        for patcher in (
            patch("torch.cuda.get_device_properties", self.properties),
            patch("torch.cuda.synchronize"),
            patch("torch.version.hip", "7.0"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _build(self, arch_list):
        """Make ``monai._C`` report ``arch_list`` as the GPU targets it was compiled for."""
        module = types.ModuleType("monai._C")
        module.rocm_arch_list = MagicMock(return_value=arch_list)  # type: ignore[attr-defined]
        # patch.dict would also drop modules imported meanwhile, and parts of PyTorch cannot be imported twice
        self.addCleanup(self._set_compiled_module, sys.modules.get("monai._C"))
        self._set_compiled_module(module)
        return module

    @staticmethod
    def _set_compiled_module(module):
        if module is None:
            sys.modules.pop("monai._C", None)
        else:
            sys.modules["monai._C"] = module

    def _call(self, module, kernel, n_out, call, device):
        """Run ``call`` on fake tensors of ``device`` and return the mock standing in for the kernel."""
        # no_grad: autograd aborts the process on a fake GPU tensor when PyTorch has no GPU support
        with torch.no_grad(), FakeTensorMode(), patch.object(module, "_C", MagicMock()) as compiled:
            outputs = [_image(device) for _ in range(n_out)]
            mocked = getattr(compiled, kernel)
            mocked.return_value = outputs[0] if n_out == 1 else outputs
            self._error = None
            try:
                call(device)
            except RuntimeError as e:
                self._error = e
        return mocked

    @parameterized.expand(ENTRY_POINTS)
    def test_missing_target_raises(self, _, module, kernel, n_out, call):
        self._build("gfx90a,gfx1100")
        mocked = self._call(module, kernel, n_out, call, "cuda:0")
        self.assertIsNotNone(self._error)
        for text in ("gfx942:sramecc+:xnack-", "compiled for: gfx90a,gfx1100", "PYTORCH_ROCM_ARCH=gfx942 "):
            self.assertIn(text, str(self._error))
        mocked.assert_not_called()

    @parameterized.expand(ENTRY_POINTS)
    def test_kernel_runs(self, _, module, kernel, n_out, call):
        """The kernel is called for a covered device, for CPU tensors, and on builds other than ROCm."""
        for case, arch_list, device, hip in (
            ("covered", "gfx90a,gfx942", "cuda:0", "7.0"),
            ("generic", "gfx9-4-generic", "cuda:0", "7.0"),
            ("not_recorded", "", "cuda:0", "7.0"),
            ("cpu", "gfx90a", "cpu", "7.0"),
            ("cuda_build", "gfx90a", "cuda:0", None),
        ):
            with self.subTest(case), patch("torch.version.hip", hip):
                _missing_target.cache_clear()
                build = self._build(arch_list)
                mocked = self._call(module, kernel, n_out, call, device)
                self.assertIsNone(self._error)
                mocked.assert_called()
                if device == "cpu" or hip is None:
                    build.rocm_arch_list.assert_not_called()

    def test_phl_features_not_scaled(self):
        """PHLFilter scales the caller's features in place, which must not happen when it raises."""
        self._build("gfx90a")
        features = MagicMock()
        with self.assertRaisesRegex(RuntimeError, "PYTORCH_ROCM_ARCH"):
            PHLFilter.forward(MagicMock(), MagicMock(device=torch.device("cuda:0")), features, [2.0])
        features.__getitem__.assert_not_called()

    def test_checked_once_per_device(self):
        module = self._build("gfx90a")
        for index in (0, 1, 0, 1, 0):
            with self.assertRaisesRegex(RuntimeError, f"cuda:{index}"):
                check_rocm_target(MagicMock(device=torch.device("cuda", index)))
        self.assertEqual(self.properties.call_count, 2)
        self.assertEqual(module.rocm_arch_list.call_count, 2)

    def test_device_without_index(self):
        """A device without an index is the current device."""
        self._build("gfx90a")
        with patch("torch.cuda.current_device", return_value=3):
            self.assertIsNotNone(missing_rocm_target(torch.device("cuda")))
        self.properties.assert_called_once_with(3)


class TestRocmRequestedTargets(unittest.TestCase):
    """Extensions compiled at run time for ``PYTORCH_ROCM_ARCH``, with the build and the device mocked."""

    def _load(self, requested, call, device_arch="gfx942:sramecc+:xnack-", hip="7.0", available=True):
        """Run ``call`` with ``PYTORCH_ROCM_ARCH=requested``. Return the mocks of the build and the device lookup."""
        environ = {k: v for k, v in os.environ.items() if k != "PYTORCH_ROCM_ARCH"}
        if requested is not None:
            environ["PYTORCH_ROCM_ARCH"] = requested
        self.properties = MagicMock(return_value=MagicMock(gcnArchName=device_arch))
        self.load = MagicMock()
        self.load.return_value.init.return_value = (None, None)
        with (
            patch.dict(os.environ, environ, clear=True),
            patch("torch.version.hip", hip),
            patch("torch.cuda.is_available", return_value=available),
            patch("torch.cuda.current_device", return_value=1),
            patch("torch.cuda.get_device_properties", self.properties),
            patch("torch.utils.cpp_extension.load", self.load),
        ):
            return call()

    @parameterized.expand(
        [
            ("other_gpu", "gfx90a", "gfx942:sramecc+:xnack-", "gfx90a"),
            ("other_gpus", "gfx90a;gfx950 gfx1100,gfx1201", "gfx942:sramecc+:xnack-", "gfx90a,gfx950,gfx1100,gfx1201"),
            ("other_generic", "gfx11-generic", "gfx942:sramecc+:xnack-", "gfx11-generic"),
            ("other_feature", "gfx942:xnack+", "gfx942:sramecc+:xnack-", "gfx942:xnack+"),
            ("generic_not_covering", "gfx11-generic", "gfx1201", "gfx11-generic"),
            ("only_space", " ", "gfx942:sramecc+:xnack-", "no GPU"),
            ("only_semicolon", ";", "gfx942:sramecc+:xnack-", "no GPU"),
            ("only_comma", ",", "gfx942:sramecc+:xnack-", "no GPU"),
            ("only_tab", "\t", "gfx942:sramecc+:xnack-", "no GPU"),
            ("other_gpu_after_tab", "\tgfx90a", "gfx942:sramecc+:xnack-", "gfx90a"),
        ]
    )
    def test_missing_target_raises(self, _, requested, device_arch, listed):
        for call in (lambda: load_module("gmm"), lambda: GaussianMixtureModel(1, 2, 1)):
            with self.assertRaises(RuntimeError) as context:
                self._load(requested, call, device_arch)
            processor = device_arch.split(":")[0]
            for text in (f"gmm would have no code for cuda:1 ({device_arch})", f"requests it for: {listed}. "):
                self.assertIn(text, str(context.exception))
            self.assertTrue(str(context.exception).endswith(f"PYTORCH_ROCM_ARCH={processor}"))
            self.properties.assert_called_once_with(1)
            self.load.assert_not_called()

    @parameterized.expand(
        [
            ("unset", None, {}),
            ("empty", "", {}),
            ("same_gpu", "gfx942", {}),
            ("same_feature", "gfx942:xnack-", {}),
            ("semicolons", "gfx90a;gfx942;", {}),
            ("spaces", "gfx90a gfx942", {}),
            ("commas", "gfx90a,gfx942", {}),
            ("whitespace", "\tgfx942\n", {}),
            ("generic", "gfx9-4-generic", {}),
            ("generic_gfx11", "gfx11-generic", {"device_arch": "gfx1100"}),
            ("native", "native", {}),
            ("spirv", "gfx90a;amdgcnspirv", {}),
            ("cuda_build", "gfx90a", {"hip": None}),
            ("no_gpu", "gfx90a", {"available": False}),
        ]
    )
    def test_builds(self, _, requested, kwargs):
        module = self._load(requested, lambda: load_module("gmm"), **kwargs)
        self.assertIs(module, self.load.return_value)
        self.load.assert_called_once()
        if not requested or "hip" in kwargs or "available" in kwargs:
            self.properties.assert_not_called()


if __name__ == "__main__":
    unittest.main()
