__all__ = (
    "plot_events",
    "plot_peth",
    "plot_peth_fast",
    "figure_scale",
    "show_scaled",
    "set_plotting_defaults",
    "set_size",
    "scale_figsize",
    "lighten_color",
    "set_equal_axis_range",
    "restore_natural_scale",
    "adjust_box_widths",
    "plot_joint_peth",
    "clean_plot3d",
    "AngleAnnotation",
    "paired_lines",
    "plot_2d_replay",
    "plot_theta_sequence_linear",
    "plot_theta_sequence_cheeseboard",
)

from .decorators import (
    AngleAnnotation,
)
from .events import plot_events, plot_peth, plot_peth_fast
from .figure_helpers import (
    adjust_box_widths,
    clean_plot3d,
    figure_scale,
    lighten_color,
    paired_lines,
    plot_joint_peth,
    restore_natural_scale,
    scale_figsize,
    set_equal_axis_range,
    set_plotting_defaults,
    set_size,
    show_scaled,
)
from .replay import plot_2d_replay
from .theta_sequences import plot_theta_sequence_cheeseboard, plot_theta_sequence_linear
