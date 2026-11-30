"""
Input/output. ISMRMRD HDF5 is the standard format for k-space and images.

Submodules import their optional dependencies (ismrmrd, h5py, nibabel, scipy, pydicom)
lazily, so `import mritorch.io` works without them.
"""
from mritorch.io.ismrmrd import read_kspace, write_kspace, read_image, write_image
from mritorch.io.header import (parse_header, header_to_xml, encoding_info, make_header,
                                sequence_parameters, user_parameters)
from mritorch.io.convert import siemens_to_ismrmrd
from mritorch.io.mpme import read_mpme, MpmeKSpace
from mritorch.io.export import to_nifti, load_mat
from mritorch.io.dicom import read_enhanced_mr, read_tfl_b1

__all__ = [
    "read_kspace", "write_kspace", "read_image", "write_image",
    "parse_header", "header_to_xml", "encoding_info", "make_header", "sequence_parameters", "user_parameters",
    "siemens_to_ismrmrd", "read_mpme", "MpmeKSpace", "to_nifti", "load_mat",
    "read_enhanced_mr", "read_tfl_b1",
]
