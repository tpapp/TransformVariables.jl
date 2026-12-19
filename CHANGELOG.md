# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added
### Changed
### Deprecated
### Removed
### Fixed

## 0.8.30

### Fixed

- correlation Cholesky inverse now supports `I` and `Diagonal` #189

## 0.8.29

### Fixed

- `as(Real, left, right)`, `TVInterval`, `TVCauchy` and `unit_vector_norm` can be traced with SparseConnectivityTracer's `TracerSparsityDetector` (regression from #184)
- `unit_vector_norm` normalizes by division, which is correctly rounded
- `inverse` of `unit_vector_norm` no longer throws for small norms or returns zeros for subnormal norms

## 0.8.28

### Added

- `TVInterval(left, right[, to_unit])`, mapping the real line to `(left, right)` with `TVLogistic` (default) or `TVCauchy`

### Changed

- `as(Real, left, right)` throws an `ArgumentError` if `right - left` is not finite (e.g. `left = -Inf`), instead of returning a transformation that produces `NaN`s

### Fixed

- `as(Real, left, right)` no longer returns values outside `[left, right]` due to rounding, and `transform` and `inverse` are more accurate near `right`; it now returns a `TVInterval` (#183)

## 0.8.27

### Added

- `TVSoftPlus()`, mapping the real line to positive numbers

- `TVCauchy()`, mapping the real line to (0, 1)

## 0.8.26

### Fixed

- Unroll `_transform_tuple` to fix `Enzyme.autodiff` on tuples of length ≥ 33 (#170)

## 0.8.25

### Changed

- compat bumps

## 0.8.24

### Changed

- minor efficiency improvement in TVExp

## 0.8.23

### Fixed

- eliminate `Union` in `as(SArray{}, ...)` implementation

## 0.8.22

### Fixed

Fixed variable capture in `StaticArrayTransformation`
(https://github.com/tpapp/TransformVariables.jl/pull/167).

## 0.8.21

### Added

Transform into structs (https://github.com/tpapp/TransformVariables.jl/pull/163/).

## 0.8.20

### Fixed

Loosen types for Reactant.jl (https://github.com/tpapp/TransformVariables.jl/pull/162)

## 0.8.19

### Added

- add a `merge` method for `NamedTuple` transformations [#150](https://github.com/tpapp/TransformVariables.jl/pull/150)

### Fixed

- Cleaned up inverse eltype calculations [#149](https://github.com/tpapp/TransformVariables.jl/pull/149)

## 0.8.18

### Added

- `getindex`, `getproperty`, `length`, and support for [Accessors.jl](https://github.com/JuliaObjects/Accessors.jl) API for tuple and named tuple transformations

### Fixed

- made nicer error messages for mismatching `NamedTuple`s in `inverse`
- `inverse_eltype` did not reshuffle mismatching `NamedTuple`s, fixed

## Old changelogs (archive)

### 0.8.17

**Changelogs were not kept** between 0.3.11 and this version. PRs reconstructing them are welcome.

### 0.3.11

- remove dependency on MacroTools for abstract dispatch workaround, but require Julia 1.3
- deprecate t(x) interface

### 0.3.10

- compat bump

### 0.3.9

- follow up changes in for LogDensityProblems

### 0.3.8

- add UnitSimplex ([#56], thanks @scheidan)

### 0.3.7

- fix some tuple index bugs (cf [#58])

### 0.3.6

- Pretty print scalar transforms ([#54], thanks @tkf)

### 0.3.5

- use new LogDensityProblems interface

- rewrite internals to work better with AD (especially Zygote)

- fix broadcasting (`Ref(transformation)` no longer necessary)

### 0.3.4

- make `inverse(::ArrayTransform)` accept `AbstractArray`

### 0.3.3

- Add ASCII aliases for common scalar transforms

### 0.3.2

- Check length of inputs for CorrCholeskyFactor
- minor doc updates for CorrCholeskyFactor

### 0.3.1

- Catch wrong size UnitVector inputs (thanks @cscherrer)

### 0.3.0

- Type stability and inference fixes
- Allow empty Tuple and NamedTuple aggregators
- Fix element type calculations, especially for AD via Flux
- Argument checks for inverse of ScaledShiftedLogistic (thanks @andreasnoack)

### 0.2.0

Sorry, no changelog before this.
