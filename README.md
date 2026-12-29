<!-- markdownlint-disable MD041 MD033 -->
<p align="center">
  <img src="./apps/gui/assets/SF_logo.svg" alt="SurFlux Logo" width="200" />
</p>

<h1 align="center">SurFlux: A High-Performance State-Space Framework for Geomorphic Dynamics</h1>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"></a>
  <a href="https://doi.org/10.5281/zenodo.24801107"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24801107.svg" alt="DOI: 10.5281/zenodo.24801107"></a>
</p>

**SurFlux** is an open-source, memory-safe Rust engine for continuous four-dimensional spatiotemporal terrain assimilation and geomorphometric analysis. Designed for researchers studying landslides, glaciology, fluvial environments, and generic geomorphological and geomorphometric inquiries. SurFlux replaces static epoch-by-epoch differencing with localized, M-robust, adaptive Spatio-Temporal Kalman Filters (ST-KF) and Iterated Extended Kalman Filters (IEKF) operating over out-of-core memory-mapped state databases.

---

## Workspace Architecture

SurFlux decouples state modelling, out-of-core binary persistence, and geomorphometric analysis across modular Rust libraries and user interfaces:

```text
  [ MULTI-TEMPORAL TOPOGRAPHIC SURVEYS ]
   - Airborne / TLS LiDAR (.las / .laz)
   - Gridded DEM Rasters (.tif)
   - Differential InSAR Displacement Rasters (.tif, update-only)
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. `state-array` — Out-of-Core Persistence & Parallel Orchestration         │
│    - Builds 2D k-d trees (LiDAR) or reflective windows (GeoTIFF)            │
│    - Manages paired memory-mapped binary files (.lsma state / .ltma sidecar)│
│    - Drives lock-free thread pools across disjoint byte-stride slots        │
└───────────────────────────────┬─────────────────────────────────────────────┘
                                │ Invokes zero-allocation per-cell kernels
                                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. `lightweight-statemodel` — Estimation Core & Sensor Physics              │
│    - Propagates bivariate Taylor polynomial & kinematic states              │
│    - Optimizes solver routing for a given system dimensionality             │
│    - Executes IEKF advection (vx, vy), Huber dampening & adaptive fading    │
└───────────────────────────────┬─────────────────────────────────────────────┘
                                │ Commits updated (x, P) & 24-byte telemetry
                                ▼
  [ PERSISTENT STATE FILE SPACE (.lsma + .ltma) ]
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. `geomorphic-analysis` — Parameterized Calculus & Tiled GeoTIFF Export    │
│    - Evaluates over 100 terrain, kinematic & uncertainty metrics            │
│    - Applies Eulerian/Lagrangian projections & 1-D Chi^2 CDF attenuation    │
│    - Streams multi-layer outputs in bounded 256 × 256 GeoTIFF tiles         │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Workspace Crates & Binaries

| Target / Crate | Type | Role |
| :--- | :--- | :--- |
| **`surflux-cli`** | Binary | Command-line interface (`create`, `update`, `analyze`, `export`, `import`, `list-layers`, `list-formats`). |
| **`surflux`** | Binary | Interactive desktop graphical user interface (GUI) for workflow configuration and inspection. |
| **`state-array`** | Library | Multi-sensor ingestion (`SharedRasterData`, `SharedLidarData`, `SharedInsarData`), StateFileSpace management, lock-free .lsma/.ltma mmap storage, and worker thread pools. |
| **`state-array-codecs`** | Library | Bidirectional archival codecs converting active `.lsma`/`.ltma` databases to and from compressed Zarr and Apache Parquet stores. |
| **`lightweight-statemodel`** | Library | Zero-allocation linear and non-linear (IEKF) state model core, custom in-place BLAS kernels, SOAR sensor error models, and state recovery. |
| **`geomorphic-analysis`** | Library | Single-pass differential geometry, information-theoretic uncertainty, and streaming GeoTIFF export engine. |

---

## System Requirements & Installation

### Prerequisites

* **Hardware:** Standard 64-bit multi-core workstation (`x86_64` or `ARM64`); minimum **8 GB RAM** recommended.
* **Software:** Rust toolchain (>= 1.85, Edition 2024) and `cargo`. Optional: QGIS, GDAL, or Python (`rasterio` / `zarr`) for inspecting output rasters and archives.

### Build & Verification

```bash
git clone https://github.com/drnewman-res/surflux.git
cd surflux

# Build release binaries (surflux-cli and surflux GUI)
cargo build --release

# Execute the automated unit and integration test suite
cargo test --workspace
```

Compiled binaries are placed in `./target/release/surflux-cli` and `./target/release/surflux` (with `.exe` on Windows).

---

## Operational CLI Workflow (`surflux-cli`)

A complete end-to-end assimilation and analysis pipeline executes through five declarative subcommands:

```bash
# 1. Initialize out-of-core state space (.lsma + .ltma) from a baseline GeoTIFF DEM
surflux-cli -t 16 create -o site_core.lsma \
  --input-raster ./data/dem_2024.tif \
  --survey-time 2024-01-01T00:00:00 \
  --poly-order 3 \
  --kin-order 1 \
  --translation \
  --time-scale days \
  --sensor-err-z 0.05 \
  --search-radius 1.5

# 2. Assimilate a revisit airborne LiDAR survey in place (non-linear IEKF + M-robust/adaptive)
surflux-cli -t 16 update -i site_core.lsma \
  --input-lidar ./data/revisit_2026.las \
  --survey-time 2026-01-01T00:00:00 \
  --search-radius 2.5 \
  --sensor-err-z 0.08

# 2b. (Optional) Assimilate a Differential InSAR interferogram between topographic surveys
surflux-cli -t 16 update -i site_core.lsma \
  --input-insar ./data/insar_asc_2026.tif \
  --insar-coherence ./data/insar_coh_2026.tif \
  --insar-heading-deg 350.0 \
  --insar-incidence-deg 35.0 \
  --insar-master-time 2026-01-01T00:00:00 \
  --survey-time 2026-01-13T00:00:00 \
  --search-radius 30.0 \
  --sensor-err-z 0.005 \
  --correlation-length 150.0

# 3. Extract multi-variant GeoTIFFs in a single memory-mapped pass
surflux-cli -t 16 analyze -i site_core.lsma \
  -p slopedeg:eulerian slopedeg:lagrangian velocityz:weighted displacedplancurvature:raw

# 4. Archive working state database to chunked Zstd-compressed Zarr
surflux-cli export -i site_core.lsma -o ./archive/site_core.zarr

# 5. Restore a working state database from Zarr across workstations
surflux-cli import -o ./restored/site_core.lsma -i ./archive/site_core.zarr
```

### CLI Reference & Inline Modifiers

* **Global Flags** *(placed before the subcommand)*: `-t, --threads <INT>` sets the worker thread count; `-v` / `-vv` enable progress and debug telemetry.
* **Inline Layer Modifiers (`analyze -p <SPEC>`)**: Request multiple reference frames and statistical noise filters in a single I/O sweep using colon-delimited suffixes (`<parameter>[:eulerian|lagrangian][:weighted|raw]`):
  * `eulerian` (`eul`) vs. `lagrangian` (`lag`): Evaluates derivatives at fixed ground coordinates (Eulerian) or along the moving material parcel trajectory (Lagrangian) frames of reference.
  * `weighted` (`w`) vs. `raw` (`u`): Attenuates noise-dominated kinematic estimates via the 1-DOF $\chi^2$ cumulative distribution function of squared signal-to-noise ratio.
    * Note: unspecified modifiers default to `eulerian` and `raw` (i.e., using unmodified local coefficients).
* **Parameter & Codec Discovery**: Run `surflux-cli list-layers` to inspect all registered metrics, including schema prerequisites and supported modifiers. Run `surflux-cli list-formats` to inspect supported archival codecs.

<details>
<summary><strong>Full Subcommand & Option Reference</strong></summary>

#### 1. `create` - Initialize Out-of-Core State Database

`surflux-cli create -o <OUTPUT_STATE_FILE> [options...]`

* `-o, --output <PATH>`: Target state file path (must end in `.lsma`; automatically creates paired `.ltma` telemetry file).
* `--input-raster <PATH>`: Input baseline GeoTIFF file (required unless `--input-lidar` is provided).
* `--input-lidar <PATH>`: Input baseline LAS/LAZ point cloud (requires `--array-width`, `--array-height`, and `--array-spacing`).
* `--survey-time <STRING>`: Survey epoch formatted as ISO 8601 `YYYY-MM-DDTHH:MM:SS`.
* `--poly-order <INT>`: Spatial Taylor polynomial degree (Default: `2`).
* `--kin-order <INT>`: Temporal derivative depth (`0` = static, `1` = velocity, `2` = acceleration; Default: `1`).
* `--translation`: Activates non-linear horizontal advection velocity tracking ($v_x, v_y$).
* `--time-scale <SCALE>`: Time unit scaling (`seconds`, `minutes`, `hours`, `days`, `weeks`, `years`; Default: `days`).
* `--array-width <INT>` / `--array-height <INT>`: State array column and row counts (auto-detected for rasters; required for LiDAR).
* `-s, --array-spacing <FLOAT>`: State array spatial cell resolution in map units.
* `--left-anchor <FLOAT>` / `--top-anchor <FLOAT>`: Western ($X_{\min}$) and northern ($Y_{\max}$) bounding coordinates of the state array (inferred from input survey metadata if omitted).
* `--epsg-code <INT>`: Target EPSG Coordinate Reference System code (inferred from input survey metadata if omitted).
* `--search-radius <FLOAT>`: Inner core neighbourhood radius in meters (Default: `1.5`).
* `--context-radius <FLOAT>`: Extended outer aperture radius used when `--translation` is enabled.
* `--init-p-diag <FLOAT>`: Initial diagonal prior covariance variance seed for WLS initialization (Default: `10.0`).
* `--sensor-err-x <FLOAT>` / `--sensor-err-y <FLOAT>` / `--sensor-err-z <FLOAT>`: Baseline sensor standard deviations in meters (Defaults: `0.05`, `0.05`, `0.10`).
* `--correlation-length <FLOAT>`: SOAR spatial cross-correlation length in meters for gridded rasters (`0.0` enables diagonal fast-path; Default: `0.0`).

#### 2. `update` - Assimilate Next-Epoch Survey Data

`surflux-cli update -i <INPUT_STATE_FILE> [options...]`

* `-i, --input <PATH>`: Path to the existing `.lsma` state database (optional `-o, --output <PATH>` clones the database before updating).
* `--input-raster <PATH>` / `--input-lidar <PATH>` / `--input-insar <PATH>`: Mutually exclusive incoming survey GeoTIFF DEM, LAS/LAZ point cloud, or Line-of-Sight (LOS) InSAR displacement GeoTIFF (in meters; requires `kinematic_order >= 1` and cells previously initialized by DEM or LiDAR).
* `--insar-heading-deg <FLOAT>` / `--insar-incidence-deg <FLOAT>`: Right-looking SAR flight azimuth clockwise from North and radar incidence angle from nadir in degrees (required with `--input-insar`; set both to `0.0` for pre-decomposed vertical ortho products).
* `--insar-master-time <STRING>`: Reference (earlier) SAR acquisition epoch formatted as `YYYY-MM-DDTHH:MM:SS` (required with `--input-insar`; slave epoch uses `--survey-time`).
* `--insar-coherence <PATH>` / `--insar-coherence-floor <FLOAT>`: Optional co-registered coherence GeoTIFF (`[0.0, 1.0]`) and minimum acceptance threshold (Default: `0.3`).
* `--insar-datum-offset <FLOAT>`: Constant reference offset in meters subtracted from valid displacement pixels (Default: `0.0`).
* `--insar-unmodeled-horiz-err <FLOAT>`: Unmodeled horizontal velocity standard deviation (`m / TimeScale`) folded into $\mathbf{R}$ when `--translation` is disabled (Default: `0.005`; overridden to `0.0` when `--translation` is active).
* `--survey-time <STRING>`: Survey epoch formatted as ISO 8601 `YYYY-MM-DDTHH:MM:SS`.
* `-r, --search-radius <FLOAT>`: Inner core neighbourhood radius (Default: `1.5`).
* `--context-radius <FLOAT>`: Extended outer aperture radius for non-linear advection tracking.
* `-q, --spectral-variance-q <FLOAT>`: Continuous process noise spectral density $q_{\text{poly}}$ for vertical polynomial kinematics (Default: `1.0`).
* `--velocity-variance-q <FLOAT>`: Random-walk acceleration spectral density $q_v$ for horizontal advection velocities (Default: `1.0`).
* `--max-iter <INT>`: Maximum Gauss-Newton iterations for IEKF advection alignment (Default: `7`).
* `--epsilon <FLOAT>`: Velocity convergence tolerance threshold (Default: `1e-4`).
* `--lm-lambda <FLOAT>`: Levenberg-Marquardt damping regularization parameter (Default: `1e-5`).
* `--robust <BOOL>` / `--robust-k0 <FLOAT>`: Enables Huber M-estimation outlier inflation and sets threshold $k_0$ (Defaults: `true`, `2.5`).
* `--adaptive <BOOL>` / `--adaptive-c0 <FLOAT>` / `--adaptive-c1 <FLOAT>`: Enables Yang adaptive covariance fading and sets discrepancy thresholds $c_0, c_1$ (Defaults: `true`, `1.0`, `None`).
* `--sensor-err-x <FLOAT>` / `--sensor-err-y <FLOAT>` / `--sensor-err-z <FLOAT>`: Sensor standard deviations in meters (Defaults: `0.05`, `0.05`, `0.10`; `--sensor-err-z` sets baseline LOS error for InSAR).
* `--correlation-length <FLOAT>`: SOAR spatial cross-correlation length in meters (Default: `0.0`).

#### 3. `analyze` - Extract Posterior Geomorphometric & Uncertainty Rasters

`surflux-cli analyze -i <INPUT_STATE_FILE> -p <SPECS...> [--frame <FRAME>] [--prob-weighted]`

* `-i, --input <PATH>`: Path to the `.lsma` state database.
* `-p, --parameters <SPECS...>` *(alias: `--layers`)*: One or more parameter specifications (supports `:eulerian`/`:lagrangian` and `:weighted`/`:raw` inline suffixes).
* `--frame <FRAME>`: Default reference frame (`eulerian` or `lagrangian`; Default: `eulerian`).
* `--prob-weighted`: Enables 1-DOF $\chi^2$ probability attenuation by default on supported kinematic/velocity layers.

#### 4. `export` & `import` - Archival Interoperability

* `surflux-cli export -i <INPUT_STATE_FILE> -o <OUTPUT_ARCHIVE>`: Exports `.lsma`/`.ltma` state records to Zstd-compressed `.zarr` or columnar `.parquet`.
* `surflux-cli import -o <OUTPUT_STATE_FILE> -i <INPUT_ARCHIVE>`: Restores native memory-mapped `.lsma`/`.ltma` files from `.zarr` or `.parquet`.

#### 5. `list-layers` & `list-formats` - Registry Inspection

* `surflux-cli list-layers`: Prints all registered geomorphometric, kinematic, uncertainty, and telemetry parameters with descriptions, supported modifiers, and schema prerequisites.
* `surflux-cli list-formats`: Prints supported archival file extensions and codec configurations.

</details>

---

## Reproducing Paper Benchmarks & Memory Profiling

Self-contained synthetic data generators and benchmark harnesses are included in the workspace so reviewers and users can reproduce all manuscript experiments without external datasets:

```bash
# Run all registered Criterion benchmarks
cargo bench

# Run individual benchmark groups (kernels, solver routing, command, or geomorphometry)
cargo bench --bench math_benches
cargo bench --bench filter_benches
cargo bench --bench command_benches
cargo bench --bench geomorphometry_benches

# Run the dhat zero-allocation update cycle verification & end-to-end memory timeline profiler
# (Generates dhat-heap.json and dhat_memory_timeline.csv in the benchmark working directory)
cargo bench -p pipeline_benchmarks --bench profile_alloc
```

---

## Building From Source Code

This project is written in pure Rust. To compile it, first install `rustc` and `cargo` by following the OS-specific instructions on the official Rust installation page (rust-lang.org/tools/install). Note that if you are on Windows, the installer will prompt you to install the Microsoft C++ Build Tools (make sure to select the "Desktop development with C++" workload). Once Rust is set up and your terminal is restarted, clone this repository, navigate into the project directory, and run `cargo build --release` to generate the optimized binary in `target/release/`.

## License & Citation

This project is licensed under the **Apache License, Version 2.0** — see the [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE) files for details.

If you use **SurFlux** in academic research or derivative software, please cite the software archive and methodological publications listed in [`CITATION.cff`](./CITATION.cff) (or click **"Cite this repository"** in the GitHub sidebar).
