#![forbid(unsafe_code)]
//! Core pure-Rust library for **Lynxpoint**: single-pass base-pair decoding of chromatin
//! loop anchors, protocol-adaptive CTCF footprints, cohesin extrusion polarity, and
//! four-strand / spatial-dispersion quality control directly from 4DN `.pairs` / `.pairs.gz` files.
//!
//! See [`refine::refine_loops_from_pairs`] and [`refine::RefineConfig`] for the primary entry point.

pub mod balance;
pub mod bin_cool;
pub mod blacklist;
pub mod caller;
pub mod cluster;
pub mod deconv;
pub mod expected;
pub mod io;
pub mod kernels;
pub mod math;
pub mod matrix;
pub mod merge;
pub mod refine;
pub mod stats;
