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

from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

import monai.data.rocjpeg_pydicom_plugin as plugin
from monai.data.image_reader import DICOM_READER_ENV_MAP, get_preferred_dicom_reader_key
from monai.transforms import LoadImage
from monai.transforms.io.array import get_default_reader_registration_order
from monai.utils import optional_import
from tests.test_utils import SkipIfNoModule, skip_if_downloading_fails

Image, has_pil = optional_import("PIL.Image")


def _jpeg(shape: tuple[int, ...], subsampling: int = 0, **kwargs) -> bytes:
    """Encode a smooth test image with Pillow."""
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    image = (xx * 3 + yy * 2) % 256
    if len(shape) == 3:
        image = np.stack([image, (xx * 5) % 256, (yy * 7) % 256], -1)
    buffer = io.BytesIO()
    options = {"quality": 90, **kwargs}
    if len(shape) == 3:
        options["subsampling"] = subsampling
    Image.fromarray(image.astype(np.uint8)).save(buffer, "JPEG", **options)
    return buffer.getvalue()


def _segment_offset(stream: bytes, marker: int) -> int:
    """Return the offset of the first ``0xFF marker`` in a JPEG stream."""
    return stream.index(bytes([0xFF, marker]))


def _runner(rows=64, columns=64, samples=1, pi="MONOCHROME2", bits=8, **options):
    """A stand-in for pydicom's DecodeRunner exposing what the plugin reads."""
    runner = SimpleNamespace(
        rows=rows, columns=columns, samples_per_pixel=samples, bits_stored=bits, photometric_interpretation=pi
    )
    runner.options = dict(options)
    runner.get_option = lambda name, default=None: runner.options.get(name, default)
    runner.set_option = runner.options.__setitem__
    return runner


def _rocjpeg_ready() -> bool:
    return plugin.is_rocjpeg_available()


class TestRocJpegDicomReaderKeys(unittest.TestCase):
    def test_env_map(self):
        self.assertEqual(DICOM_READER_ENV_MAP["rocjpeg"], "rocjpegpydicomreader")
        with patch.dict(os.environ, {"MONAI_DICOM_READER": "rocjpeg"}):
            self.assertEqual(get_preferred_dicom_reader_key(), "rocjpegpydicomreader")
            self.assertEqual(get_default_reader_registration_order()[-1], "rocjpegpydicomreader")

    def test_default_order_keeps_itk_first(self):
        with patch.dict(os.environ, {}, clear=True):
            order = get_default_reader_registration_order()
        self.assertLess(order.index("rocjpegpydicomreader"), order.index("itkreader"))

    def test_binding_not_imported_on_loadimage_init(self):
        code = (
            "import warnings;warnings.filterwarnings('ignore');"
            "import monai, sys; "
            "from monai.transforms import LoadImage; "
            "LoadImage(); "
            "print('rocpyjpegdecode' in sys.modules)"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "False")


@unittest.skipUnless(has_pil, "Pillow is needed to encode test streams")
class TestRocJpegFrameCheck(unittest.TestCase):
    def test_supported_streams(self):
        self.assertEqual(plugin._baseline_frame_problem(_jpeg((64, 80))), "")
        for subsampling in (0, 1, 2):
            with self.subTest(subsampling=subsampling):
                self.assertEqual(plugin._baseline_frame_problem(_jpeg((96, 64, 3), subsampling)), "")

    def test_restart_markers(self):
        stream = _jpeg((128, 128, 3), 2, restart_marker_blocks=1)
        self.assertIn(b"\xff\xdd", stream)
        self.assertEqual(plugin._baseline_frame_problem(stream), "")

    def test_rejected_streams(self):
        baseline = _jpeg((64, 64, 3), 2)
        sof = _segment_offset(baseline, 0xC0)
        sos = _segment_offset(baseline, 0xDA)
        sos_end = sos + 2 + int.from_bytes(baseline[sos + 2 : sos + 4], "big")
        cases = {
            "SOF1": (baseline[: sof + 1] + b"\xc1" + baseline[sof + 2 :], "SOF1"),
            "progressive": (_jpeg((64, 64, 3), 2, progressive=True), "SOF2"),
            "4:1:1": (baseline[: sof + 11] + b"\x41" + baseline[sof + 12 :], "subsampling"),
            "32x32": (_jpeg((32, 32)), "smaller than 64x64"),
            "no scan": (baseline[:sos] + b"\xff\xd9", "no scan data"),
            "empty scan": (baseline[:sos_end] + b"\xff\xd9", "empty scan"),
            "truncated": (baseline[: len(baseline) // 2], "no end-of-image marker"),
            "not a JPEG": (b"\x00" * 128, "start-of-image"),
            "12-bit": (baseline[: sof + 4] + b"\x0c" + baseline[sof + 5 :], "12-bit"),
        }
        for name, (stream, reason) in cases.items():
            with self.subTest(name):
                self.assertIn(reason, plugin._baseline_frame_problem(stream))

    def test_rejected_frames_never_reach_gpu(self):
        baseline = _jpeg((64, 64))
        no_scan = baseline[: _segment_offset(baseline, 0xDA)] + b"\xff\xd9"
        cpu = MagicMock(return_value=b"cpu")
        with (
            patch.object(plugin, "_decode_on_gpu") as gpu,
            patch.object(plugin, "_warned_reasons", set()),
            patch.dict(plugin._displaced_plugins, {"cpu": cpu}, clear=True),
        ):
            for stream, runner in (
                (no_scan, _runner()),
                (_jpeg((32, 32)), _runner(32, 32)),
                (baseline, _runner(bits=12)),
                (_jpeg((64, 64, 3)), _runner(samples=3, pi="RGB")),
                (_jpeg((64, 64, 3)), _runner(samples=3, pi="YBR_FULL", as_rgb=False)),
            ):
                with self.assertWarnsRegex(UserWarning, "on the CPU"):
                    self.assertEqual(plugin._decode_frame(stream, runner), b"cpu")
            gpu.assert_not_called()

    def test_gpu_errors_are_raised(self):
        cpu = MagicMock(return_value=b"cpu")
        with (
            patch.object(plugin, "_decode_on_gpu", side_effect=RuntimeError("boom")),
            patch.dict(plugin._displaced_plugins, {"cpu": cpu}, clear=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "rocJPEG failed"):
                plugin._decode_frame(_jpeg((64, 64)), _runner())
        cpu.assert_not_called()

    def test_reference_check_rejects_wrong_pixels(self):
        with patch.object(plugin, "_decode_on_gpu", return_value=np.zeros((64, 64, 3), np.uint8)):
            self.assertIn("differs", plugin._check_reference_decodes())

    def test_reference_check_accepts_correct_pixels(self):
        gray, rgb = plugin._reference_images()
        outputs = [np.repeat(gray[..., None], 3, -1), rgb]
        with patch.object(plugin, "_decode_on_gpu", side_effect=outputs):
            self.assertEqual(plugin._check_reference_decodes(), "")


@SkipIfNoModule("pydicom")
class TestRocJpegPydicomReader(unittest.TestCase):
    @patch("monai.data.rocjpeg_pydicom_plugin.register_as_decoder_plugin", return_value=True)
    @patch("monai.data.rocjpeg_pydicom_plugin.is_rocjpeg_available", return_value=True)
    def test_reader_registers_plugin_lazily(self, _mock_available, mock_register):
        from monai.data import RocJpegPydicomReader

        reader = RocJpegPydicomReader()
        mock_register.assert_not_called()
        self.assertFalse(reader.verify_suffix("x.png"))
        mock_register.assert_not_called()
        self.assertTrue(reader.verify_suffix("tests/testing_data/CT_DICOM"))
        mock_register.assert_called_once()

    @patch("monai.data.rocjpeg_pydicom_plugin.rocjpeg_unavailable_reason", return_value="no ROCm GPU")
    @patch("monai.data.rocjpeg_pydicom_plugin.is_rocjpeg_available", return_value=False)
    def test_verify_suffix_without_rocjpeg(self, _mock_available, _mock_reason):
        from monai.data import RocJpegPydicomReader

        reader = RocJpegPydicomReader()
        with self.assertWarnsRegex(UserWarning, "no ROCm GPU"):
            self.assertFalse(reader.verify_suffix("tests/testing_data/CT_DICOM"))

    @patch("monai.data.rocjpeg_pydicom_plugin.register_as_decoder_plugin", return_value=True)
    @patch("monai.data.rocjpeg_pydicom_plugin.is_rocjpeg_available", return_value=True)
    def test_to_gpu_ignored(self, _mock_available, _mock_register):
        from monai.data import RocJpegPydicomReader

        with self.assertWarnsRegex(UserWarning, "ignores to_gpu=True"):
            reader = RocJpegPydicomReader(to_gpu=True)
        self.assertFalse(reader.to_gpu)

    @patch("monai.data.rocjpeg_pydicom_plugin.register_as_decoder_plugin", return_value=True)
    @patch("monai.data.rocjpeg_pydicom_plugin.is_rocjpeg_available", return_value=True)
    def test_load_image_env(self, _mock_available, _mock_register):
        with patch.dict(os.environ, {"MONAI_DICOM_READER": "rocjpeg"}):
            loader = LoadImage(image_only=True)
            self.assertEqual(type(loader.readers[-1]).__name__, "RocJpegPydicomReader")

    @patch("monai.data.rocjpeg_pydicom_plugin.rocjpeg_unavailable_reason", return_value="not available")
    @patch("monai.data.rocjpeg_pydicom_plugin.is_rocjpeg_available", return_value=False)
    def test_load_image_falls_back_when_unavailable(self, _mock_available, _mock_reason):
        with patch.dict(os.environ, {"MONAI_DICOM_READER": "rocjpeg"}):
            loader = LoadImage(image_only=True)
            self.assertEqual(type(loader.readers[-1]).__name__, "RocJpegPydicomReader")
            with self.assertWarnsRegex(UserWarning, "not available"):
                img = loader("tests/testing_data/CT_DICOM")
        self.assertEqual(tuple(img.shape), (16, 16, 4))


@SkipIfNoModule("pydicom")
@unittest.skipUnless(has_pil, "Pillow is needed for the CPU reference decode")
@unittest.skipUnless(sys.platform.startswith("linux"), "rocJPEG decoding is supported on Linux only")
class TestRocJpegPydicomReaderIntegration(unittest.TestCase):
    """Compare rocJPEG decoding with pydicom's CPU decoding; needs rocPyDecode and a ROCm GPU."""

    # rocJPEG matches libjpeg within 1 for grayscale and 4:4:4. For subsampled colour (4:2:2 and 4:2:0)
    # rocJPEG replicates each chroma sample while libjpeg interpolates (fancy upsampling), so the two
    # differ at sharp colour edges; those streams are compared on the mean difference with a bound on the
    # largest one. The 4:2:2 +s2 sample is smooth enough to stay within 3. The last file is a multi-frame
    # 4:2:2 sample from pydicom's downloadable test data, not bundled with pydicom.
    SAMPLES = (
        ("SC_rgb_dcmtk_+eb+cy+s4.dcm", 3, None),
        ("SC_rgb_dcmtk_+eb+cy+s2.dcm", 3, None),
        ("SC_rgb_dcmtk_+eb+cy+np.dcm", 80, 3.0),
        ("SC_rgb_jpeg_lossy_gdcm.dcm", 80, 3.0),
        ("examples_ybr_color.dcm", 80, 3.0),
        ("color3d_jpeg_baseline.dcm", 80, 3.0),
    )

    @classmethod
    def setUpClass(cls):
        if not _rocjpeg_ready():
            raise unittest.SkipTest(f"rocJPEG is not available: {plugin.rocjpeg_unavailable_reason()}")

    def tearDown(self):
        plugin.unregister_as_decoder_plugin()

    def _compare(self, path, max_abs, max_mean):
        from pydicom.pixels.decoders import JPEGBaseline8BitDecoder

        from monai.data import PydicomReader, RocJpegPydicomReader

        plugin.unregister_as_decoder_plugin()
        cpu_reader = PydicomReader()
        expected, _ = cpu_reader.get_data(cpu_reader.read(path))

        reader = RocJpegPydicomReader()
        reader._ensure_setup()
        self.assertEqual(list(JPEGBaseline8BitDecoder._available), [plugin.ROCJPEG_PLUGIN_LABEL])
        with patch.object(plugin, "_decode_on_gpu", wraps=plugin._decode_on_gpu) as gpu:
            actual, _ = reader.get_data(reader.read(path))
        self.assertGreater(gpu.call_count, 0, "rocJPEG did not decode the frames")
        self.assertEqual(actual.shape, expected.shape)
        diff = np.abs(np.asarray(actual, dtype=np.float64) - np.asarray(expected, dtype=np.float64))
        self.assertLessEqual(diff.max(), max_abs)
        if max_mean is not None:
            self.assertLessEqual(diff.mean(), max_mean)

    def test_pydicom_samples(self):
        from pydicom.data import get_testdata_file

        for filename, max_abs, max_mean in self.SAMPLES:
            with self.subTest(filename=filename):
                with skip_if_downloading_fails():
                    path = get_testdata_file(filename)
                if path is None:
                    self.skipTest(f"{filename} is not available from pydicom")
                self._compare(path, max_abs, max_mean)

    def test_grayscale(self):
        from pydicom.dataset import Dataset, FileMetaDataset
        from pydicom.encaps import encapsulate
        from pydicom.uid import JPEGBaseline8Bit, SecondaryCaptureImageStorage, generate_uid

        frames = [_jpeg((128, 96)), _jpeg((128, 96), quality=75)]
        ds = Dataset()
        ds.file_meta = FileMetaDataset()
        ds.file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
        ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
        ds.file_meta.TransferSyntaxUID = JPEGBaseline8Bit
        ds.file_meta.ImplementationClassUID = generate_uid()
        ds.SOPClassUID = SecondaryCaptureImageStorage
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID
        ds.Rows, ds.Columns, ds.NumberOfFrames = 128, 96, len(frames)
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
        ds.PixelData = encapsulate(frames)
        ds["PixelData"].VR = "OB"
        with tempfile.TemporaryDirectory() as tempdir:
            path = os.path.join(tempdir, "gray.dcm")
            ds.save_as(path, enforce_file_format=True)
            self._compare(path, 1, None)

    def test_other_transfer_syntax_stays_on_cpu(self):
        from pydicom.data import get_testdata_file

        from monai.data import PydicomReader, RocJpegPydicomReader

        path = get_testdata_file("JPEG2000.dcm", download=False)
        if path is None:
            self.skipTest("JPEG2000.dcm is not bundled with pydicom")
        cpu_reader = PydicomReader()
        try:
            expected, _ = cpu_reader.get_data(cpu_reader.read(path))
        except Exception as error:
            self.skipTest(f"pydicom cannot decode JPEG 2000 here: {error}")
        reader = RocJpegPydicomReader()
        with patch.object(plugin, "_decode_on_gpu", wraps=plugin._decode_on_gpu) as gpu:
            actual, _ = reader.get_data(reader.read(path))
        gpu.assert_not_called()
        np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
