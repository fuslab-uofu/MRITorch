"""
Quantitative parameter mapping (relaxometry fits).

- `fit_t1_rdnls_pr`: inversion-recovery T1, reduced-dimension NLS with
  polarity restoration (Barral et al., MRM 2010;64:1057-67).
- `fit_monoexp` / `fit_monoexp_ml`: mono-exponential T2, least squares or
  non-central-chi maximum likelihood.
- `cpmg_dictionary`, `fit_t2_epg`, `fit_t2_epg_ml`: slice-profile EPG T2.
- `ncchi_logpdf`, `cartesian_noise_sigma`, `background_sigma`: noise model.
- `mpme_te_table`, `fit_t2star`, `b0_from_echoes`: MPME-derived T2* and B0;
  `fit_sphere_dipole`, `compare_b0_slope`: B0 checks.
"""
from mritorch.mapping.t1 import fit_t1_rdnls_pr
from mritorch.mapping.t2 import fit_monoexp, fit_monoexp_ml
from mritorch.mapping.epg_t2 import slice_profile, cpmg_dictionary, fit_t2_epg, fit_t2_epg_ml
from mritorch.mapping.noise import ncchi_logpdf, background_sigma, cartesian_noise_sigma
from mritorch.mapping.t2star import fit_t2star
from mritorch.mapping.b0 import b0_from_echoes, fit_sphere_dipole, compare_b0_slope, GAMMA_HZ_PER_T
from mritorch.mapping.te import mpme_te_table

__all__ = ["fit_t1_rdnls_pr", "fit_monoexp", "fit_monoexp_ml", "slice_profile", "cpmg_dictionary", "fit_t2_epg",
           "fit_t2_epg_ml", "ncchi_logpdf", "background_sigma", "cartesian_noise_sigma", "fit_t2star",
           "b0_from_echoes", "fit_sphere_dipole", "compare_b0_slope", "GAMMA_HZ_PER_T", "mpme_te_table"]
