# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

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
