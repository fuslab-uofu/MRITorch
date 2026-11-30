"""Enhanced MR DICOM reader and Siemens tfl B1 map (plan Step 8)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

try:
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
except ImportError:                                                   # optional [dicom] extra
    pydicom = None

ENHANCED_MR = "1.2.840.10008.5.1.4.1.1.4.1"
ROWS, COLS, DR, DC = 6, 5, 1.5, 2.0
ROW_DIR, COL_DIR = (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)                 # coronal, as the tfl series
IPP = [(-90.0, 47.2, 59.0), (-90.0, 15.2, 59.0), (-90.0, -7.2, 59.0)]


def _item(**kw):
    d = Dataset()
    for k, v in kw.items():
        setattr(d, k, v)
    return d


def _siemens_block(item, creator, values):
    """Siemens XA layout: private SQ xxFE under `creator`, whose single item holds `values` {offset: (VR, value)}."""
    inner = Dataset()
    blk = inner.private_block(0x0021, creator, create=True)
    for off, (vr, val) in values.items():
        blk.add_new(off, vr, val)
    item.private_block(0x0021, creator, create=True).add_new(0xFE, "SQ", Sequence([inner]))


def write_enhanced(path, pixels, image_type, flip_angle, slope=1.0, intercept=0.0, rel_table=None,
                   rel_table_frame=None, patient_position="HFS"):
    """Minimal Siemens-like Enhanced MR file: per-frame position/orientation/spacing/rescale, shared timing."""
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = ENHANCED_MR
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = ENHANCED_MR, meta.MediaStorageSOPInstanceUID
    ds.ImageType = image_type
    ds.SeriesDescription = "tfl_b1map_test"
    ds.PatientPosition = patient_position
    ds.NumberOfFrames = pixels.shape[0]
    ds.Rows, ds.Columns = pixels.shape[1:]
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.PixelData = np.ascontiguousarray(pixels.astype(np.uint16)).tobytes()
    shared = _item(MRTimingAndRelatedParametersSequence=Sequence([_item(FlipAngle=flip_angle, RepetitionTime=5700)]))
    if rel_table is not None:                           # RelTablePosition, TablePositionOrigin, table position
        _siemens_block(shared, "SIEMENS MR SDS 01", {0x05: ("IS", list(rel_table)), 0x25: ("SL", [0, 0, -1129]),
                                                     0x31: ("IS", -1166)})
    ds.SharedFunctionalGroupsSequence = Sequence([shared])
    frames = []
    for f in range(pixels.shape[0]):
        frames.append(_item(
            PlanePositionSequence=Sequence([_item(ImagePositionPatient=list(IPP[f]))]),
            PlaneOrientationSequence=Sequence([_item(ImageOrientationPatient=list(ROW_DIR + COL_DIR))]),
            PixelMeasuresSequence=Sequence([_item(PixelSpacing=[DR, DC], SliceThickness=2.0)]),
            PixelValueTransformationSequence=Sequence([_item(RescaleSlope=slope, RescaleIntercept=intercept)]),
            FrameContentSequence=Sequence([_item(InStackPositionNumber=f + 1)]),
        ))
        frame_rel = rel_table if rel_table_frame is None else rel_table_frame
        if frame_rel is not None:
            _siemens_block(frames[-1], "SIEMENS MR SDI 02", {0x59: ("IS", list(frame_rel))})
    ds.PerFrameFunctionalGroupsSequence = Sequence(frames)
    ds.save_as(path, enforce_file_format=True)


@unittest.skipIf(pydicom is None, "pydicom not installed ([dicom] extra)")
class TestEnhancedMr(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        g = np.random.default_rng(0)
        self.px = g.integers(0, 2000, size=(3, ROWS, COLS))

    def tearDown(self):
        self.tmp.cleanup()

    def test_geometry_values_and_rescale(self):
        from mritorch.io.dicom import read_enhanced_mr
        p = self.dir / "mag.dcm"
        write_enhanced(p, self.px, ["ORIGINAL", "PRIMARY", "M", "NONE"], 12, slope=2.0, intercept=-5.0)
        im = read_enhanced_mr(p)
        self.assertEqual(im.dims, ("slice", "z", "y", "x"))
        self.assertEqual(tuple(im.data.shape), (3, 1, ROWS, COLS))
        self.assertTrue(torch.equal(im.data[:, 0], torch.from_numpy(2.0 * self.px - 5.0).to(im.data.dtype)))
        self.assertEqual(im.meta["flip_angle"], 12.0)
        self.assertEqual(im.meta["image_type"], ["ORIGINAL", "PRIMARY", "M", "NONE"])
        self.assertEqual(im.meta["patient_position"], "HFS")
        # DICOM: pixel (row r, column c) of frame f sits at IPP_f + c * dc * row_dir + r * dr * col_dir (LPS mm)
        for f in range(3):
            A = im.slice_geometry[f].affine.numpy()
            for r, c in ((0, 0), (ROWS - 1, 0), (0, COLS - 1), (3, 2)):
                expect = np.asarray(IPP[f]) + c * DC * np.asarray(ROW_DIR) + r * DR * np.asarray(COL_DIR)
                self.assertTrue(np.allclose(A @ [c, r, 0, 1], np.r_[expect, 1], atol=1e-9), (f, r, c))
            self.assertTrue(np.allclose(im.slice_geometry[f].slice_dir, (0.0, 1.0, 0.0)))   # row x col
            self.assertAlmostEqual(im.slice_geometry[f].fov[2], 2.0)

    def test_tfl_b1_scaling_and_type_check(self):
        from mritorch.io.dicom import read_tfl_b1
        p = self.dir / "fa.dcm"
        write_enhanced(p, self.px, ["ORIGINAL", "PRIMARY", "FLIP ANGLE MAP", "NONE"], 80)
        b1 = read_tfl_b1(p)
        self.assertTrue(torch.allclose(b1.data[:, 0], torch.from_numpy(self.px / 800.0).to(b1.data.dtype)))
        self.assertEqual(b1.meta["units"], "ratio")
        self.assertEqual(b1.meta["nominal_flip_angle"], 80.0)
        q = self.dir / "mag.dcm"
        write_enhanced(q, self.px, ["ORIGINAL", "PRIMARY", "M", "NONE"], 12)
        with self.assertRaises(ValueError):
            read_tfl_b1(q)

    def test_raw_reference_removes_rel_table_position(self):
        from mritorch.io.dicom import read_enhanced_mr
        p = self.dir / "t.dcm"
        write_enhanced(p, self.px, ["ORIGINAL", "PRIMARY", "M", "NONE"], 12, rel_table=(0, 0, -37))
        dcm = read_enhanced_mr(p)
        raw = read_enhanced_mr(p, reference="raw")
        self.assertEqual(dcm.meta["rel_table_position"], [0.0, 0.0, -37.0])
        self.assertEqual(dcm.meta["reference"], "dicom")
        self.assertEqual(raw.meta["reference"], "raw")
        for f in range(3):                                            # DICOM = raw + RelTablePosition
            d = np.subtract(dcm.slice_geometry[f].position, raw.slice_geometry[f].position)
            self.assertTrue(np.allclose(d, (0.0, 0.0, -37.0)), d)
            self.assertEqual(raw.slice_geometry[f].read_dir, dcm.slice_geometry[f].read_dir)
        self.assertTrue(torch.equal(raw.data, dcm.data))

    def test_raw_reference_errors_and_warnings(self):
        from mritorch.io.dicom import read_enhanced_mr
        q = self.dir / "none.dcm"
        write_enhanced(q, self.px, ["ORIGINAL", "PRIMARY", "M", "NONE"], 12)
        self.assertIsNone(read_enhanced_mr(q).meta["rel_table_position"])
        with self.assertRaises(ValueError):                           # no tag: cannot convert
            read_enhanced_mr(q, reference="raw")
        r = self.dir / "mismatch.dcm"
        write_enhanced(r, self.px, ["ORIGINAL", "PRIMARY", "M", "NONE"], 12, rel_table=(0, 0, -37),
                       rel_table_frame=(0, 0, -30))
        with self.assertRaises(ValueError):                           # shared and per-frame copies disagree
            read_enhanced_mr(r, reference="raw")
        with self.assertWarns(UserWarning):                           # default read still works, value dropped
            self.assertIsNone(read_enhanced_mr(r).meta["rel_table_position"])
        w = self.dir / "ffs.dcm"
        write_enhanced(w, self.px, ["ORIGINAL", "PRIMARY", "M", "NONE"], 12, rel_table=(0, 0, -37),
                       patient_position="FFS")
        with self.assertWarns(UserWarning):                           # only HFS verified (D35)
            read_enhanced_mr(w, reference="raw")
        with self.assertRaises(ValueError):
            read_enhanced_mr(q, reference="scanner")

    def test_directory_with_one_file(self):
        from mritorch.io.dicom import read_enhanced_mr
        write_enhanced(self.dir / "a.dcm", self.px, ["ORIGINAL", "PRIMARY", "M", "NONE"], 12)
        self.assertEqual(tuple(read_enhanced_mr(self.dir).data.shape), (3, 1, ROWS, COLS))
        write_enhanced(self.dir / "b.dcm", self.px, ["ORIGINAL", "PRIMARY", "M", "NONE"], 12)
        with self.assertRaises(ValueError):
            read_enhanced_mr(self.dir)


if __name__ == "__main__":
    unittest.main()
