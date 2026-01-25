from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import typer
from tqdm import tqdm

app = typer.Typer(add_completion=False)

# Defaults for locating BVH files and the underlying runner script.
DEFAULT_DATASET_DIR = Path("~/Desktop/arm_teleop/lafan_dataset").expanduser()
DEFAULT_PATTERN = "**/*.bvh"
REPO_ROOT = Path(__file__).resolve().parent
RUNNER_SCRIPT = REPO_ROOT / "scripts" / "bvh_to_robot_with_twist_log.py"


def _collect_bvh_files(
    bvh_file: Optional[Path], dataset_dir: Path, pattern: str
) -> List[Path]:
    if bvh_file:
        resolved = bvh_file.expanduser()
        if not resolved.exists():
            typer.echo(f"BVH file not found: {resolved}", err=True)
            raise typer.Exit(code=1)
        return [resolved]

    root = dataset_dir.expanduser()
    if not root.exists():
        typer.echo(f"Dataset directory not found: {root}", err=True)
        raise typer.Exit(code=1)

    files = sorted(root.rglob(pattern))
    if not files:
        typer.echo(f"No BVH files matched pattern '{pattern}' under {root}", err=True)
        raise typer.Exit(code=1)
    return files


def _default_log_path(
    bvh_path: Path, dataset_dir: Path, log_dir: Optional[Path]
) -> Path:
    # Default to the dataset root to keep all logs together
    directory = log_dir.expanduser() if log_dir else dataset_dir
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{bvh_path.stem}_GMR.csv"


def _default_save_path(bvh_path: Path, robot: str, save_dir: Optional[Path]) -> Path:
    directory = save_dir.expanduser() if save_dir else bvh_path.parent
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{bvh_path.stem}_{robot}.pkl"


def _run_command(command: List[str]) -> int:
    return subprocess.run(command).returncode


@app.command()
def run(
    bvh_file: Optional[Path] = typer.Option(
        None,
        "--bvh-file",
        "-f",
        help="Single BVH file to process. If provided, pattern/dataset-dir are ignored.",
    ),
    pattern: str = typer.Option(
        DEFAULT_PATTERN,
        "--pattern",
        "-p",
        help="Glob pattern (relative to dataset dir) for selecting BVH files.",
        show_default=True,
    ),
    dataset_dir: Path = typer.Option(
        DEFAULT_DATASET_DIR,
        "--dataset-dir",
        "-d",
        help="Directory searched for BVH files when --bvh-file is not provided.",
        show_default=True,
    ),
    robot: str = typer.Option(
        "unitree_g1",
        "--robot",
        "-r",
        help="Robot argument forwarded to bvh_to_robot_with_log.py.",
        show_default=True,
    ),
    log_dir: Optional[Path] = typer.Option(
        None,
        "--log-dir",
        help="Directory for generated CSV log files (defaults to the dataset dir).",
    ),
    log_file: Optional[Path] = typer.Option(
        None,
        "--log-file",
        help="Exact CSV log file path (only valid when running a single BVH).",
    ),
    save_dir: Optional[Path] = typer.Option(
        None,
        "--save-dir",
        help="Directory for generated pickle files (defaults to alongside each BVH).",
    ),
    save_path: Optional[Path] = typer.Option(
        None,
        "--save-path",
        help="Exact pickle output path (only valid when running a single BVH).",
    ),
    rate_limit: bool = typer.Option(
        False,
        "--rate-limit/--no-rate-limit",
        help="Forward --rate_limit flag to the retargeting script.",
        show_default=True,
    ),
    record_video: bool = typer.Option(
        False,
        "--record-video/--no-record-video",
        help="Forward --record_video flag to the retargeting script.",
        show_default=True,
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite/--skip-existing",
        help="Overwrite existing log/save files instead of skipping.",
        show_default=True,
    ),
    no_viewer: bool = typer.Option(
        False,
        "--no-viewer/--viewer",
        help="Disable the MuJoCo viewer when running the retargeting script.",
        show_default=True,
    ),
) -> None:
    if not RUNNER_SCRIPT.exists():
        typer.echo(f"Runner script not found: {RUNNER_SCRIPT}", err=True)
        raise typer.Exit(code=1)

    dataset_root = dataset_dir.expanduser()
    bvh_files = _collect_bvh_files(bvh_file, dataset_root, pattern)
    if (log_file or save_path) and len(bvh_files) != 1:
        typer.echo(
            "The --log-file/--save-path options may only be used when processing a single BVH file.",
            err=True,
        )
        raise typer.Exit(code=1)

    typer.echo(f"Found {len(bvh_files)} BVH file(s). Using {RUNNER_SCRIPT.name}.")

    failures: List[Tuple[Path, int]] = []

    for path in tqdm(bvh_files, desc="Processing BVH files", unit="file"):
        if log_file:
            log_path = log_file.expanduser()
            log_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            log_path = _default_log_path(path, dataset_root, log_dir)

        if save_path:
            save_out = save_path.expanduser()
            save_out.parent.mkdir(parents=True, exist_ok=True)
        else:
            save_out = _default_save_path(path, robot, save_dir)

        if not overwrite and log_path.exists() and save_out.exists():
            tqdm.write(f"→ {path.name} (outputs exist, skipping)")
            continue

        cmd = [
            sys.executable,
            str(RUNNER_SCRIPT),
            "--bvh_file",
            str(path),
            "--robot",
            robot,
            "--log_file",
            str(log_path),
            "--save_path",
            str(save_out),
        ]

        if rate_limit:
            cmd.append("--rate_limit")
        if record_video:
            cmd.append("--record_video")
        if no_viewer:
            cmd.append("--no_viewer")

        tqdm.write(f"→ {path.name} (log: {log_path.name}, save: {save_out.name})")
        return_code = _run_command(cmd)
        if return_code != 0:
            failures.append((path, return_code))
            tqdm.write(
                f"Run failed (exit code {return_code}) for {path}", file=sys.stderr
            )

    if failures:
        typer.echo(
            f"{len(failures)} file(s) failed while running {RUNNER_SCRIPT.name}:", err=True
        )
        for failed_path, code in failures:
            typer.echo(f"- {failed_path} (exit code {code})", err=True)
        raise typer.Exit(code=1)

    typer.echo("All runs completed successfully.")


if __name__ == "__main__":
    app()
