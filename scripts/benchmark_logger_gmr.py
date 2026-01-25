import csv
from pathlib import Path
import time
import mujoco
import numpy as np


class BenchmarkLogger:
    """
    Logs data for benchmarking IK algorithms.

    Logs robot qpos, wall clock time, and IK computation time to a CSV file.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, log_file: str | Path):
        """
        Initializes the logger.

        Args:
            model (mujoco.MjModel): The MuJoCo model.
            data (mujoco.MjData): The MuJoCo data.
            log_file (str or Path): The path to the log file.
        """
        self.model = model
        self.data = data
        self.log_file = Path(log_file)

        # Create directory if it doesn't exist
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

        self.file = open(self.log_file, "w", newline="")
        self.writer = csv.writer(self.file)

        # Write header
        header = ["timestep", "wall_clock_time", "ik_time"]
        qpos_header = [f'qpos_{i}' for i in range(self.model.nq)]
        header.extend(qpos_header)
        self.writer.writerow(header)

    def log(self, wall_clock_time: float, ik_time: float, qpos=None):
        """
        Logs the current data.

        Args:
            wall_clock_time (float): The wall clock time since the start of the simulation.
            ik_time (float): The time it took to compute the IK solution.
            qpos (array-like, optional): The generalized joint positions to log.
        """
        decimals = 6  # Configurable precision for logging (e.g., microseconds for times, sufficient for qpos)

        if qpos is not None:
            qpos = np.asarray(qpos, dtype=float)
            if qpos.shape[0] != self.model.nq:
                raise ValueError(
                    f"Received qpos of length {qpos.shape[0]}, "
                    f"but model expects length {self.model.nq}"
                )
            self.data.qpos[:] = qpos
            qpos_values = [round(float(x), decimals) for x in qpos]
        else:
            qpos_values = [round(float(x), decimals) for x in self.data.qpos]

        row = [
            round(self.data.time, decimals),
            round(wall_clock_time, decimals),
            round(ik_time, decimals)
        ] + qpos_values

        self.writer.writerow(row)

    def close(self):
        """
        Closes the log file.
        """
        if self.file:
            self.file.close()
            self.file = None
            print(f"Benchmark data saved to {self.log_file}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
