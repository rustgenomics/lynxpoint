//! High-resolution sparse OMP PSF deconvolution + NB-LRT + 2D local guard loop caller,
//! plus standalone `poly_rate`-normalized 1D insulation barriers, directional extrusion stripes,
//! and 50 kb off-diagonal SV quarantine.
//!
//! Powered directly by `ChromData` (`.mcool`, `.cool`, `.pairs`, `.pairs.gz` with `--norm robust|ice|auto`).

pub mod band;
pub mod dd;
#[allow(clippy::module_inception)]
pub mod deconvolve;
pub mod model1d;
pub mod pipeline;
pub mod prony;
pub mod psf;
