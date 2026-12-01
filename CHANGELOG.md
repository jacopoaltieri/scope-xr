# Changelog

All notable changes to SCOPE-XR will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.5.2] - 2026-12-01

### Fixed

- Now skipping Hough detection in PSF correctly skips the cropping

### Fixed

## [1.5.1] - 2026-11-23

### Fixed

- Fixed sinogram test
  
## [1.5.0] - 2026-11-23

### Added

- Added tilt angle for MTF calculation
- Monotonic conditioning on ESF profiles for MTF calculation
- Each PSF profile is independently shifted to center its COM before reconstructing the PSF, as suggested by Forster et al. 

### Changed

- Sinogram based MTF now averages the contribution of the two opposite profiles in order to reduce noise
- Circle detection now supports float values to increase precision
- Now apply a Hann window to the LSF profile before computing MTF, in accordance with IEC standards
- MTF plot now stops after MTF10% instead of Nyquist
   
### Removed

- Removed tail truncation in MTF to align with IEC standards


## [1.4.2] - 2026-10-29

### Added

- Now perform a restricted circle search if magnification is provided. Could help the Hough detection for uncommon set-ups.

## [1.4.1] - 2026-10-29

### Added

- Added download links to example images in the documentation

### Fixed

- Fixed documentation warnings

## [1.4.0] - 2026-10-27

### Added

- Added focal-spot oversampling controls to the GUI.
- Added missing tests

### Changed

- Updated usage documentation for focal-spot oversampling.

### Fixed

- Added the missing Gaussian sigma control to the PSF GUI oversampling settings
- Corrected the behavior when skipping Hough Transform

## [1.3.8] - 2026-10-26

### Added

- Added support for .dicom and .IMA (standard for Siemens Healtineers devices)

## [1.3.7] - 2026-10-15

### Added

- Added missing pypi banner in the documentation

### Changed

- Updated documentation to match 1.3.6 changes
 
## [1.3.6] - 2026-10-15

### Added

- Added the `scopexr-confex` command to export the bundled default YAML configuration files.
- Added tests covering configuration export to the current directory and a custom output directory.

### Changed

- Updated the README with configuration export instructions.

## [1.3.5] - 2026-09-17

### Changed

- FIX: Fixed wrong label on profile plotters
- FIX: psf_runner now correctly applies the image cropping around the circle
- FIX: Now both horizontal and vertical MTF are computed in the same way
- Added configurable crop `width_factor` to YAML files, parsers, and GUI (defaults: 1.8 for FS and 1.2 for PSF)


## [1.3.4] - 2026-07-31

### Changed

- FIX: Fixed various linting and typing errors
- FIX: Hough detection now gracefully fails
- FIX: psf_runner now correctly applies the image cropping around the circle


## [1.3.3] - 2026-07-27

### Changed

- FIX: Gui now loads configuration files correctly
- Renamed the function "reconstruct_focal_spot" to "reconstruct_blurring_kernel", since it is unified for FS and PSF


## [1.3.2] - 2026-07-26

### Changed

- Modified PyPi flags, fixed logo path in readme


## [1.3.1] - 2026-07-26

### Added

- Added github workflow to publish release and push on PyPi


## [1.3.0] - 2026-06-23

### Changed

- DEPRECATION: the parameter "resample2" has been renamed in "oversampling_factor". The deprecated name still works but will be removed in the next Major version.
- GUI "FS" and "PSF" tabs now show only the necessary settings; all the advanced parameters are moved to the "advanced" tab.
- The YAML configuration files are now more structured. This is only a visual change.
- Fix: configuration loading warnings now show up in the GUI and not in the command line.
- Fix: if the cropped ROI extends outside of the image, the full image is now passed instead of the program failing.

## [1.2.4] - 2026-06-08

### Added

- Added `_extrapolate_lsf_tails` to extend LSF tails with an exponential fit to reduce truncation artifacts when computing the MTF.
- Added `compute_1d_mtf_from_sino` to compute 1D MTF directly from sinogram columns.
- Added `get_mtf_at_freq` helper for interpolated MTF values at arbitrary frequencies.

### Changed

- `compute_1d_mtf` now applies tail extrapolation and improved normalization for more stable MTF estimates.
- Docstrings and example usage updated in `scopexr.mtf_calc`.

## [1.2.3] - 2026-05-07

### Changed

- Replaced the PSF oversampled sinogram derivative with a Savitzky-Golay based derivative to reduce binning artifacts.
- Improved robustness for low oversampling factors and empty wedge cases in sinogram extraction.
- Updated the sinogram extraction/reconstruction tests and PSF runner to match the new extraction flow.

## [1.2.2] - 2026-03-20

### Changed

- Multiple shifting now calls pre-existing function instead of building its own.
- Code linting to improve readability

## [1.2.1] - 2026-03-17

### Changed

- Refactored FWHM and FW15M in a single function
- PSF pipeline now doesn't break if no_hough is passed
- Fixed axes labels on summary plot

## [1.2.0] - 2026-03-16

### Changed

- Refactored sinogram processing into two dedicated modules: `scopexr.sinogram_extraction` (profile/sinogram extraction and centering) and `scopexr.sinogram_reconstruction` (filtered back-projection reconstruction)
- Updated FS/PSF runners to use the new extraction and reconstruction modules directly
- Renamed sinogram test module to `tests/test_sinogram_extraction_reconstruction.py`
- Removed profile-averaging workflow from the analysis pipeline


## [1.1.9] - 2026-02-24

### Changed

- Now compute FW15M (Full Width at 15% Max) instead of FW10M, to comply with IEC standards
- Implemented baseline subtraction and integral normalization for profile plotting to comply with IEC standards
- Profiles are in mm if pixel size and magnification are given
- Profiles are computed as projection of the penumbra rather than from a single sinogram profile
- Removed "wide/narrow" in favor of "horizontal/vertical"
- Updated docs

## [1.1.8] - 2026-02-16

### Added

- DICOM (`.dcm`) image loading support
- DICOM preview support in the GUI file picker

### Changed

- Updated docs, README, and tests to cover DICOM support

## [1.1.7] - 2026-01-16

### Changed

- Simplified PSF oversampling to a single pipeline controlled by `gaussian_sigma` (0/None = direct binning, >0 = fine-grid blur)
- Removed `oversample_strategy` and `resample1` flags from CLI/YAML/GUI; final coarse resample now always uses binned statistics
- Gaussian and non-Gaussian oversampling paths share unified binning logic for consistency
- Updated docs to reflect the new oversampling interface

## [1.1.6] - 2026-01-15

### Changed

- Various speed-ups using vectorized operations
- Improved angle selection for FS recon
- Improved code comments for readability (only for devs)
- Improved file linting (only for devs)

## [1.1.5] - 2026-01-09

### Added

- Comprehensive documentation improvements
- Quickstart guide for new users
- Troubleshooting section
- References and citations documentation
- Contributing guidelines
- This changelog file
- "Advanced" tab in the GUI to modify Hough circle detection parameters
  

### Changed

- Developer dependencies now include ruff for code linting
- Version bump for documentation updates
- Improved project metadata

## [1.1.0] - 2025

### Added

- GUI interface with PyQt6
- Focal spot analysis module
- PSF (Point Spread Function) analysis module
- Support for multiple image formats (.png, .tif, .raw)
- Automatic circle detection using Hough Transform
- Filtered back-projection reconstruction
- Configurable YAML-based parameter system
- CLI tools: `scopexr-fs`, `scopexr-psf`, `scopexr-gui`
- Comprehensive test suite
- Sphinx documentation

### Features

#### Focal Spot Analysis

- 2D focal spot reconstruction
- Edge-derivative method implementation
- Multiple reconstruction filters (ramp, Shepp-Logan, Hamming, etc.)
- Automatic magnification estimation
- Sinogram symmetrization
- Axis shift correction for centering errors
- Profile averaging for noise reduction
- FWHM measurements in horizontal and vertical directions

#### PSF Analysis

- 2D detector PSF reconstruction
- Sub-pixel oversampling capability
- MTF (Modulation Transfer Function) calculation
- Gaussian fitting for PSF characterization
- Azimuthal profile analysis

#### GUI Features

- Separate tabs for Focal Spot and PSF analysis
- Image preview functionality
- Interactive parameter editing
- Live console output
- Direct YAML config file editing
- Batch-friendly design

#### CLI Features

- Full parameter override capability
- YAML configuration file support
- Batch processing ready
- Comprehensive help documentation

### Technical Improvements

- Robust error handling
- Progress reporting
- Automatic output directory creation
- Results saved as PNG and TIFF images and text files

## [1.0.0] - 2024 (Initial Release)

### Added

- Basic focal spot and PSF analysis functionality
- Initial implementation of reconstruction algorithms
- Command-line interface
- Core image processing utilities

---

## Version Numbering

SCOPE-XR follows Semantic Versioning (MAJOR.MINOR.PATCH):

- **MAJOR**: Incompatible API changes
- **MINOR**: New functionality (backwards-compatible)
- **PATCH**: Bug fixes (backwards-compatible)

## Types of Changes

- **Added**: New features
- **Changed**: Changes in existing functionality
- **Deprecated**: Soon-to-be removed features
- **Removed**: Removed features
- **Fixed**: Bug fixes
- **Security**: Security vulnerability fixes

## Links
- [Paper] (https://aapm.onlinelibrary.wiley.com/doi/10.1002/mp.70513)
- [Repository](https://github.com/jacopoaltieri/scope-xr)
- [Documentation](https://scope-xr.readthedocs.io/)
- [Issue Tracker](https://github.com/jacopoaltieri/scope-xr/issues)

## Reporting Issues

If you encounter bugs or have feature requests, please open an issue on GitHub with:

- Clear description of the issue
- Steps to reproduce (for bugs)
- Expected vs. actual behavior
- SCOPE-XR version and Python version
- Operating system

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on how to contribute to SCOPE-XR.