#!/usr/bin/env python3
"""
SurFlux CLI Automation Wrapper.

Orchestrates the compiled SurFlux geomorphic surface dynamics analysis engine
using modern Python typing, structured configuration, and proper exception handling.
"""

import logging
import subprocess
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path


logger = logging.getLogger(__name__)

class SurfluxExecutionError(RuntimeError):
    """Raised when the underlying SurFlux CLI binary exits with a non-zero status."""


class ReferenceFrame(StrEnum):
    """Physical coordinate reference frame for parameter extraction."""

    EULERIAN = "eulerian"
    LAGRANGIAN = "lagrangian"


class TimeScale(StrEnum):
    """Temporal step normalization units."""

    SECONDS = "seconds"
    MINUTES = "minutes"
    HOURS = "hours"
    DAYS = "days"
    WEEKS = "weeks"
    YEARS = "years"


@dataclass(frozen=True)
class ParameterRequest:
    """Typed specification for an output raster parameter and its modifiers."""

    parameter: str
    frame: ReferenceFrame | None = None
    weighted: bool | None = None

    def to_cli_spec(self) -> str:
        """Format as `<Parameter>[:eulerian|lagrangian][:weighted|raw]`."""
        tokens = [self.parameter]
        if self.frame is not None:
            tokens.append(self.frame.value)
        if self.weighted is not None:
            tokens.append("weighted" if self.weighted else "raw")
        return ":".join(tokens)


@dataclass
class SensorConfig:
    """Sensor noise, spatial correlation, and dual-aperture search parameters."""

    search_radius: float = 1.5
    context_radius: float | None = None
    sensor_err_x: float = 0.05
    sensor_err_y: float = 0.05
    sensor_err_z: float = 0.10
    correlation_length: float = 0.0

    def to_cli_args(self) -> list[str]:
        """Convert sensor and aperture settings into CLI flags."""
        args = [
            "--search-radius", str(self.search_radius),
            "--sensor-err-x", str(self.sensor_err_x),
            "--sensor-err-y", str(self.sensor_err_y),
            "--sensor-err-z", str(self.sensor_err_z),
            "--correlation-length", str(self.correlation_length),
        ]
        if self.context_radius is not None:
            args.extend(["--context-radius", str(self.context_radius)])
        return args


@dataclass
class FilterConfig:
    """Kalman filter, IEKF solver, robust M-estimation, and adaptive fading parameters."""

    spectral_variance_q: float = 1.0
    velocity_variance_q: float = 1.0
    max_iter: int = 7
    epsilon: float = 1e-4
    lm_lambda: float = 1e-5
    robust: bool = True
    huber_k0: float = 2.5
    adaptive: bool = True
    yang_c0: float = 1.0
    yang_c1: float | None = None

    def to_cli_args(self) -> list[str]:
        """Convert filter policy fields into `update` CLI flags."""
        args = [
            "--spectral-variance-q", str(self.spectral_variance_q),
            "--velocity-variance-q", str(self.velocity_variance_q),
            "--max-iter", str(self.max_iter),
            "--epsilon", str(self.epsilon),
            "--lm-lambda", str(self.lm_lambda),
            "--robust-k0", str(self.huber_k0),
            "--adaptive-c0", str(self.yang_c0),
        ]
        if self.robust:
            args.append("--robust")
        if self.adaptive:
            args.append("--adaptive")
        if self.yang_c1 is not None:
            args.extend(["--adaptive-c1", str(self.yang_c1)])
        return args

class Surflux:
    """Python interface for driving the compiled SurFlux CLI."""

    def __init__(
        self,
        binary_path: str | Path,
        state_db: str | Path,
        threads: int | None = None,
    ) -> None:
        self.binary_path = Path(binary_path).resolve()
        self.state_db = Path(state_db).resolve()
        self.threads = threads

        if not self.binary_path.is_file():
            raise FileNotFoundError(f"SurFlux engine binary not found at: {self.binary_path}")

    def _execute(
        self,
        subcommand: str,
        subcommand_args: list[str] | None = None,
        verbosity: int = 1,
        capture_output: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        """Assemble global flags and execute a SurFlux subcommand."""
        cmd = [str(self.binary_path)]

        if self.threads is not None:
            cmd.extend(["--threads", str(self.threads)])
        if verbosity > 0:
            cmd.append(f"-{'v' * verbosity}")

        cmd.append(subcommand)
        if subcommand_args:
            cmd.extend(subcommand_args)

        logger.info("Executing SurFlux CLI: %s", " ".join(cmd))

        try:
            return subprocess.run(
                cmd,
                check=True,
                text=True,
                capture_output=capture_output,
            )
        except subprocess.CalledProcessError as exc:
            stderr_msg = f"\n{exc.stderr.strip()}" if exc.stderr else ""
            raise SurfluxExecutionError(
                f"SurFlux subcommand '{subcommand}' failed with exit code {exc.returncode}{stderr_msg}"
            ) from exc

    @staticmethod
    def _build_input_args(
        input_raster: str | Path | None = None,
        input_lidar: str | Path | None = None,
    ) -> list[str]:
        """Validate and format optional raster or LiDAR input paths."""
        if not input_raster and not input_lidar:
            raise ValueError("Either 'input_raster' or 'input_lidar' must be provided.")
        args: list[str] = []
        if input_raster:
            args.extend(["--input-raster", str(Path(input_raster).resolve())])
        if input_lidar:
            args.extend(["--input-lidar", str(Path(input_lidar).resolve())])
        return args

    def create_database(
        self,
        survey_time: datetime,
        input_raster: str | Path | None = None,
        input_lidar: str | Path | None = None,
        poly_order: int = 2,
        kin_order: int = 1,
        translation: bool = False,
        time_scale: TimeScale | str = TimeScale.DAYS,
        array_width: int | None = None,
        array_height: int | None = None,
        array_spacing: float | None = None,
        top_anchor: float | None = None,
        left_anchor: float | None = None,
        epsg_code: int | None = None,
        init_p_diag: float = 10.0,
        sensor_config: SensorConfig | None = None,
        verbosity: int = 1,
    ) -> None:
        """Initialize a new memory-mapped state file database from a baseline survey."""
        s_config = sensor_config or SensorConfig()
        scale_str = time_scale.value if isinstance(time_scale, TimeScale) else time_scale.lower()

        args = [
            "--output-state-file", str(self.state_db),
            "--poly-order", str(poly_order),
            "--kin-order", str(kin_order),
            "--time-scale", scale_str,
            "--survey-time", survey_time.strftime("%Y-%m-%dT%H:%M:%S"),
            "--init-p-diag", str(init_p_diag),
            *s_config.to_cli_args(),
            *self._build_input_args(input_raster, input_lidar),
        ]

        if translation:
            args.append("--translation")
        if array_width is not None:
            args.extend(["--array-width", str(array_width)])
        if array_height is not None:
            args.extend(["--array-height", str(array_height)])
        if array_spacing is not None:
            args.extend(["--array-spacing", str(array_spacing)])
        if top_anchor is not None:
            args.extend(["--top-anchor", str(top_anchor)])
        if left_anchor is not None:
            args.extend(["--left-anchor", str(left_anchor)])
        if epsg_code is not None:
            args.extend(["--epsg-code", str(epsg_code)])

        self._execute("create", args, verbosity=verbosity)

    def update_database(
        self,
        survey_time: datetime,
        input_raster: str | Path | None = None,
        input_lidar: str | Path | None = None,
        output_state_db: str | Path | None = None,
        sensor_config: SensorConfig | None = None,
        filter_config: FilterConfig | None = None,
        verbosity: int = 1,
    ) -> Path:
        """
        Fuse a new temporal survey dataset into the state database.

        If `output_state_db` is provided, branches the database non-destructively
        and updates `self.state_db` to point to the new output file.
        """
        s_config = sensor_config or SensorConfig()
        f_config = filter_config or FilterConfig()

        args = [
            "--input-state-file", str(self.state_db),
            "--survey-time", survey_time.strftime("%Y-%m-%dT%H:%M:%S"),
            *s_config.to_cli_args(),
            *f_config.to_cli_args(),
            *self._build_input_args(input_raster, input_lidar),
        ]

        resolved_output = Path(output_state_db).resolve() if output_state_db else self.state_db
        if output_state_db is not None:
            args.extend(["--output-state-file", str(resolved_output)])

        self._execute("update", args, verbosity=verbosity)
        self.state_db = resolved_output
        return self.state_db

    def analyze_parameters(
        self,
        parameters: list[str | ParameterRequest],
        default_frame: ReferenceFrame | str = ReferenceFrame.EULERIAN,
        prob_weighted: bool = False,
        verbosity: int = 1,
    ) -> None:
        """Extract current state vectors and generate geomorphic derivative GeoTIFF maps."""
        if not parameters:
            raise ValueError("'parameters' must contain at least one parameter specification.")

        frame_str = (
            default_frame.value
            if isinstance(default_frame, ReferenceFrame)
            else default_frame.lower()
        )
        spec_tokens = [
            p.to_cli_spec() if isinstance(p, ParameterRequest) else p
            for p in parameters
        ]

        args = [
            "--input-state-file", str(self.state_db),
            "--frame", frame_str,
            "--parameters", *spec_tokens,
        ]
        if prob_weighted:
            args.append("--prob-weighted")

        self._execute("analyze", args, verbosity=verbosity)

    def export_data(self, output_archive: str | Path, verbosity: int = 1) -> None:
        """Export native state array structures to an open-format archive (.parquet, .zarr)."""
        args = [
            "--input-state-file", str(self.state_db),
            "--output-archive", str(Path(output_archive).resolve()),
        ]
        self._execute("export", args, verbosity=verbosity)

    def import_data(self, input_archive: str | Path, verbosity: int = 1) -> None:
        """Reconstruct a native state array database from an open-format archive."""
        args = [
            "--output-state-file", str(self.state_db),
            "--input-archive", str(Path(input_archive).resolve()),
        ]
        self._execute("import", args, verbosity=verbosity)

    def list_layers(self) -> str:
        """Return the formatted parameter registry table from the SurFlux binary."""
        return self._execute("list-layers", verbosity=0, capture_output=True).stdout

    def list_formats(self) -> str:
        """Return the supported interoperability archive formats from the SurFlux binary."""
        return self._execute("list-formats", verbosity=0, capture_output=True).stdout

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    workspace = Path("./project_workspace")
    workspace.mkdir(parents=True, exist_ok=True)

    engine = Surflux(
        binary_path="./target/release/surflux-cli",
        state_db=workspace / "site_delta.lsma",
        threads=16,
    )

    try:
        logger.info("Initializing automated morphodynamic orchestration...")

        # 1. Create database from baseline DEM with horizontal advection enabled
        engine.create_database(
            survey_time=datetime(2026, 6, 1, 12, 0, 0),
            input_raster="./data/baseline_dem.tif",
            translation=True,
            init_p_diag=15.0,
            sensor_config=SensorConfig(search_radius=1.5, context_radius=3.5),
            verbosity=2,
        )

        # 2. Update database with temporal LiDAR scan (with non-destructive branching)
        engine.update_database(
            survey_time=datetime(2026, 10, 31, 12, 0, 0),
            input_lidar="./data/lidar_scan_t1.las",
            output_state_db=workspace / "site_delta_t1.lsma",
            sensor_config=SensorConfig(search_radius=1.5, context_radius=3.5),
            filter_config=FilterConfig(spectral_variance_q=1.2, velocity_variance_q=0.8, yang_c1=3.0),
            verbosity=1,
        )

        # 3. Generate derivative geomorphic layers mixing frames and significance weighting
        engine.analyze_parameters(
            parameters=[
                "Elevation",
                ParameterRequest("SlopeDeg", frame=ReferenceFrame.EULERIAN),
                ParameterRequest("SlopeDeg", frame=ReferenceFrame.LAGRANGIAN),
                ParameterRequest("PlanarVelocity", weighted=True),
                "VolumetricDisplacement",
                "VolumetricDisplacementUncertainty",
                "TotalChangeProbability",
            ],
            default_frame=ReferenceFrame.EULERIAN,
            prob_weighted=False,
            verbosity=1,
        )

        # 4. Export final state tensors to Zarr
        engine.export_data(
            output_archive=workspace / "geomorphic_tensors.zarr",
            verbosity=1,
        )

        logger.info("Spatio-temporal pipeline orchestration completed successfully.")

    except (FileNotFoundError, ValueError, SurfluxExecutionError) as err:
        logger.error("Pipeline failed: %s", err)
