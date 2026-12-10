# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.1.6] - 2026-12-09

### Changed
- Depends on `autogeom==0.0.9` (was 0.0.7) and `ktdata==0.0.5` (was 0.0.4).

## [0.1.5] - 2026-12-09

### Added

- `autotherm.prep.conformer`: a final `ktdata.Conformer` from a geometry, a Hessian
  (hartree/bohr²), and E_elec, with the near-zero cutoff, E₀ from the unscaled
  frequencies, and the scale factors.

## [0.1.4] - 2026-12-09

### Changed
 - **Breaking:** `pf` takes ktdata's new `Conformer` (a `geometry`, `excited_levels`,
   and a ground level of degeneracy 2S + 1 or `ground_degeneracy`); q_el = g₀ +
   Σ gᵢ e^(-Eᵢ/kT)
 - **Breaking:** masses, moments of inertia, and linearity come from autogeom
   (`Geometry.masses`, `principal_axes`, and `rotor_kind`); `rotation` takes a
   `Geometry` in place of the moments. autotherm now depends on `autogeom==0.0.7`

### Removed
 - **Breaking:** `MASSES`, `masses`, `LINEAR_RATIO`, and `inertia_moments`

## [0.1.3] - 2026-12-08

### Added
 - `autotherm.thermo`: C_P, H - E₀ and S from a `PartitionFunctionOutput`, as a
   `Thermo` table (`from_partition_function`, exported from `autotherm`); the
   pressure for S is a `pint.Quantity`, 1 bar by default

### Changed
 - Require ktdata 0.0.3, whose shape types come from `autogeom.types`

## [0.1.2] - 2026-12-08

### Changed
 - `partition_function` sets `program_version` to autotherm's version, so
   callers (such as ktcompute's `autotherm` codec) no longer fill it in
 - The version lives in `autotherm/_version.py`, exported as
   `autotherm.__version__`

## [0.1.1] - 2026-12-08

### Added
 - Initial RRHO partition function implementation (previous version, 0.1.0)

### Changed
 - Rename `partition_functions` to `partition_function` as this function
   returns data for a single partition function

## [0.1.0] - 2026-12-08

## [0.0.0] - 2026-12-02
