"""Plot continuous 2D sweeps and theta-triggered posteriors on the cheeseboard."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from neuro_py.ensemble import ThetaSequenceConfig, analyze_theta_sequences
from neuro_py.plotting import plot_theta_sequence_cheeseboard
from tools.benchmark_theta_sequences import load_task_inputs


def main() -> None:
    """Render both figures from a cheeseboard recording folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("basepath", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epoch")
    args = parser.parse_args()
    task = load_task_inputs(args.basepath, "cheeseboard", epoch_name=args.epoch)
    out = args.out or Path("results", "theta_sequences", args.basepath.name)
    with threadpool_limits(limits=1, user_api="blas"):
        result = analyze_theta_sequences(
            task.time,
            task.position,
            task.spikes,
            cycles=task.cycles,
            anchor_spike_times=task.anchor_spike_times,
            phase_reference="Saved CA1so theta boundaries",
            config=ThetaSequenceConfig(bin_step_s=0.005, align_to_trigger=True),
        )
        plot_theta_sequence_cheeseboard(
            task.basepath,
            task.time,
            task.position,
            task.spikes,
            task.cycles,
            result.cycles,
            out,
            theta_channel=task.theta_channel,
            anchor_spike_times=task.anchor_spike_times,
            epoch_name=task.metadata["epoch"],
            export_pdf=True,
        )


if __name__ == "__main__":
    main()
