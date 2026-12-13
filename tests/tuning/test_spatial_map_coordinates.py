import pickle

import nelpy as nel
import numpy as np
import pytest
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter
from scipy.stats import binned_statistic_dd

from neuro_py.tuning.maps import NDimensionalBinner, SpatialMap


def _make_map(
    dimensions: int,
    limits: tuple[float, float] | None,
    binsize: float,
    continuous: bool = False,
    dimension_bounds: bool = False,
    sigma: float | list[float] = 0,
    smooth_before_division: bool = False,
    interpolate_dwell: bool = False,
) -> SpatialMap:
    timestamps = np.arange(80) / 40
    low, high = (0.1, 4.4) if limits is None else limits
    coordinates = np.linspace(low, high, len(timestamps))
    pos = nel.AnalogSignalArray(
        np.tile(coordinates, (dimensions, 1)), timestamps=timestamps, fs=40
    )
    if continuous:
        data = nel.AnalogSignalArray(
            np.vstack((2 + coordinates**2, 5 - coordinates)),
            timestamps=timestamps,
            fs=40,
        )
    else:
        data = nel.SpikeTrainArray(
            [np.array([0.15, 0.5, 1, 1.5]), np.array([0.3, 0.9, 1.7])], fs=20000
        )
    kwargs = {}
    if limits is not None:
        if dimension_bounds:
            kwargs["dim_minmax"] = [list(limits)] * dimensions
        else:
            kwargs["x_minmax"] = list(limits)
            if dimensions == 2:
                kwargs["y_minmax"] = list(limits)
    return SpatialMap(
        pos,
        data,
        speed_thres=0,
        s_binsize=binsize,
        tuning_curve_sigma=sigma,
        smooth_before_division=smooth_before_division,
        interpolate_dwell=interpolate_dwell,
        min_duration=0,
        **kwargs,
    )


@pytest.mark.parametrize("dimensions", [1, 2])
@pytest.mark.parametrize("continuous", [False, True])
@pytest.mark.parametrize("dimension_bounds", [False, True])
@pytest.mark.parametrize(
    "limits,binsize,expected_edges",
    [
        ((0, 4.5), 2.5, [0, 2.5, 5]),
        ((0, 5), 2.5, [0, 2.5, 5]),
        ((2, 6.5), 2.5, [2, 4.5, 7]),
        ((-4, 0.5), 2.5, [-4, -1.5, 1]),
        ((0, 1), 2.5, [0, 2.5]),
        ((0, 0.45), 0.25, [0, 0.25, 0.5]),
        ((0.1, 0.4), 0.1, [0.1, 0.2, 0.3, 0.4]),
        (None, 3, [0, 3, 6]),
    ],
)
def test_coordinates_and_values_match_histogram_bins(
    dimensions: int,
    continuous: bool,
    dimension_bounds: bool,
    limits: tuple[float, float] | None,
    binsize: float,
    expected_edges: list[float],
) -> None:
    spatial = _make_map(dimensions, limits, binsize, continuous, dimension_bounds)
    edges = [spatial.x_edges] + ([spatial.y_edges] if dimensions == 2 else [])
    reported_edges = (
        [spatial.tc.bins] if dimensions == 1 else [spatial.xbins, spatial.ybins]
    )
    reported_centers = (
        [spatial.bin_centers]
        if dimensions == 1
        else [spatial.xbin_centers, spatial.ybin_centers]
    )
    expected_centers = (np.asarray(expected_edges[:-1]) + expected_edges[1:]) / 2
    for counted, reported, centers in zip(edges, reported_edges, reported_centers):
        np.testing.assert_allclose(counted, expected_edges, atol=1e-12)
        np.testing.assert_allclose(reported, expected_edges, atol=1e-12)
        np.testing.assert_allclose(centers, expected_centers, atol=1e-12)

    # Independent histograms check that correcting coordinates preserves counts,
    # occupancy, unsmoothed rates and continuous-signal bin means.
    pos = spatial.pos[spatial.run_epochs]
    occupancy = np.histogramdd(pos.data.T, bins=edges)[0] / pos.fs
    np.testing.assert_allclose(spatial.occupancy, occupancy)
    for unit, values in enumerate(spatial.st_run.data):
        sample_times = spatial.st_run.abscissa_vals if continuous else values
        positions = np.column_stack(
            [
                np.interp(sample_times, pos.abscissa_vals, coordinate)
                for coordinate in pos.data
            ]
        )
        if continuous:
            expected = binned_statistic_dd(
                positions, values, statistic="mean", bins=edges
            )[0]
            expected = np.nan_to_num(expected)
            # The configured background floor also applies to continuous maps.
            expected = np.maximum(expected, spatial.minbgrate)
        else:
            counts = np.histogramdd(positions, bins=edges)[0]
            expected = np.divide(
                counts, occupancy, out=np.zeros_like(counts), where=occupancy > 0
            )
        np.testing.assert_allclose(spatial.ratemap[unit], expected)


@pytest.mark.parametrize("dimensions", [1, 2])
@pytest.mark.parametrize("continuous", [False, True])
def test_smoothing_uses_histogram_bin_widths(dimensions: int, continuous: bool) -> None:
    raw = _make_map(dimensions, (0, 4.5), 2.5, continuous)
    smoothed = _make_map(dimensions, (0, 4.5), 2.5, continuous, sigma=1.25)
    expected = gaussian_filter(
        raw.ratemap, sigma=(0,) + (1.25 / 2.5,) * dimensions, mode="reflect"
    )
    np.testing.assert_allclose(smoothed.ratemap, expected)
    np.testing.assert_array_equal(smoothed.occupancy, raw.occupancy)


@pytest.mark.parametrize("sigma", [[0, 1], [1, 0], [1, 2]])
@pytest.mark.parametrize("continuous", [False, True])
def test_2d_smoothing_respects_each_axis(sigma: list[float], continuous: bool) -> None:
    raw = _make_map(2, (0, 5), 1, continuous)
    smoothed = _make_map(2, (0, 5), 1, continuous, sigma=sigma)
    expected = gaussian_filter(raw.ratemap, sigma=(0, *sigma), mode="reflect")
    np.testing.assert_allclose(smoothed.ratemap, expected)


@pytest.mark.parametrize("dimensions", [1, 2, 3])
@pytest.mark.parametrize("smooth_before_division", [False, True])
def test_zero_sampled_dwell_does_not_leave_raw_spike_counts(
    dimensions: int, smooth_before_division: bool
) -> None:
    timestamps = np.arange(5) / 20
    pos = nel.AnalogSignalArray(
        np.tile([0.1, 0.1, 2.1, 2.1, 2.1], (dimensions, 1)),
        timestamps=timestamps,
        fs=20,
    )
    # Both transition spikes interpolate into the unsampled middle bin.
    spikes = nel.SpikeTrainArray([0.025, 0.075, 0.076], fs=20000)
    spatial = SpatialMap(
        pos,
        spikes,
        speed_thres=0,
        s_binsize=1,
        tuning_curve_sigma=0,
        min_duration=0,
        smooth_before_division=smooth_before_division,
    )
    first, middle = (0,) * dimensions, (1,) * dimensions
    assert spatial.occupancy[middle] == 0
    assert spatial.ratemap[0][middle] == 0
    assert spatial.ratemap[0][first] == pytest.approx(10)


@pytest.mark.parametrize("dimensions", [1, 2, 3])
def test_spike_defaults_smooth_counts_and_dwell(dimensions: int) -> None:
    timestamps = np.arange(40) / 40
    coordinates = np.repeat([1.0, 7.0], [8, 32])
    pos = nel.AnalogSignalArray(
        np.tile(coordinates, (dimensions, 1)), timestamps=timestamps, fs=40
    )
    spikes = nel.SpikeTrainArray(
        [timestamps[[1, 2]], timestamps[[20, 25, 30]]], fs=20000
    )
    spatial = SpatialMap(pos, spikes, speed_thres=0, dim_minmax=[[0, 9]] * dimensions)
    assert spatial.s_binsize == 3
    assert spatial.min_duration == 0
    assert spatial.smooth_before_division
    assert not spatial.interpolate_dwell
    assert not spatial.mask_after_smoothing
    dwell = np.zeros((3,) * dimensions)
    dwell[(0,) * dimensions] = 8 / 40
    dwell[(2,) * dimensions] = 32 / 40
    counts = np.zeros((2, *dwell.shape))
    counts[(0,) + (0,) * dimensions] = 2
    counts[(1,) + (2,) * dimensions] = 3
    support = gaussian_filter(dwell, sigma=5 / 3)
    expected = gaussian_filter(counts, sigma=(0,) + (5 / 3,) * dimensions) / support
    np.testing.assert_allclose(spatial.ratemap, expected)
    np.testing.assert_allclose(spatial.smoothed_occupancy, support)
    # Nelpy information metrics can replace occupancy zeros with epsilon.
    spatial.spatial_information()
    np.testing.assert_array_equal(spatial.occupancy, dwell)
    np.testing.assert_array_equal(spatial.occupancy_mask, dwell > 0)


@pytest.mark.parametrize("dimensions", [1, 2, 3])
def test_continuous_defaults_stay_unchanged(dimensions: int) -> None:
    source = _make_map(dimensions, (0, 9), 3, continuous=True)
    spatial = SpatialMap(source.pos, source.st, speed_thres=0)
    assert spatial.tuning_curve_sigma == 3
    assert spatial.min_duration == 0.05
    assert not spatial.smooth_before_division
    expected = gaussian_filter(source.ratemap, sigma=(0,) + (1,) * dimensions)
    np.testing.assert_allclose(spatial.ratemap, expected)


@pytest.mark.parametrize("dimensions", [1, 2, 3])
def test_explicit_minimum_dwell_accepts_two_40_hz_samples(dimensions: int) -> None:
    # A small sampling rate error is typical when inferred from timestamps.
    fs = 40 * (1 + 1e-11)
    timestamps = np.arange(12) / fs
    coordinates = np.repeat([0.25, 1.25, 2.25], [1, 2, 9])
    pos = nel.AnalogSignalArray(
        np.tile(coordinates, (dimensions, 1)), timestamps=timestamps, fs=fs
    )
    spikes = nel.SpikeTrainArray(timestamps[[0, 1, 4]], fs=20000)
    spatial = SpatialMap(
        pos, spikes, speed_thres=0, s_binsize=1, tuning_curve_sigma=0, min_duration=0.05
    )
    np.testing.assert_array_equal(spatial.smoothed_occupancy, spatial.occupancy)

    single_sample, two_samples = (0,) * dimensions, (1,) * dimensions
    assert spatial.min_duration == 0.05
    assert spatial.occupancy[single_sample] == pytest.approx(1 / fs)
    assert spatial.ratemap[0][single_sample] == 0
    assert spatial.occupancy[two_samples] < 0.05
    assert not spatial.occupancy_mask[single_sample]
    assert spatial.occupancy_mask[two_samples]
    assert spatial.ratemap[0][two_samples] == pytest.approx(fs / 2)


@pytest.mark.parametrize("dimensions", [1, 2, 3])
@pytest.mark.parametrize("min_duration", [0, 0.1])
@pytest.mark.parametrize("interpolate_dwell", [False, True])
@pytest.mark.parametrize("smooth_before_division", [False, True])
def test_smoothing_counts_and_occupancy_weights_rates_by_sampling(
    dimensions: int,
    min_duration: float,
    interpolate_dwell: bool,
    smooth_before_division: bool,
) -> None:
    timestamps = np.arange(40) / 40
    coordinates = np.repeat([0.25, 1.25], [2, 38])
    bin_widths = np.arange(1, dimensions + 1)
    pos = nel.AnalogSignalArray(
        bin_widths[:, None] * coordinates, timestamps=timestamps, fs=40
    )
    spikes = nel.SpikeTrainArray([timestamps[[1]], timestamps[[10, 20, 30]]], fs=20000)
    edges = [width * np.arange(8) for width in bin_widths]
    if smooth_before_division:
        sigma_bins = np.linspace(0.8, 0.5, dimensions)
        sigma = sigma_bins * bin_widths
    else:
        sigma = 0.8
        sigma_bins = sigma / bin_widths
    options = {
        "speed_thres": 0,
        "s_binsize": bin_widths,
        "dim_minmax": [[0, edge[-1]] for edge in edges],
        "tuning_curve_sigma": sigma,
        "smooth_mode": "constant",
        "min_duration": min_duration,
    }
    spatial = SpatialMap(
        pos,
        spikes,
        smooth_before_division=smooth_before_division,
        interpolate_dwell=interpolate_dwell,
        **options,
    )

    pos_run = spatial.pos[spatial.run_epochs]
    if interpolate_dwell:
        crossing_time = timestamps[1] + 0.75 * (timestamps[2] - timestamps[1])
        occupancy = np.zeros((7,) * dimensions)
        occupancy[(0,) * dimensions] = crossing_time - pos_run.abscissa_vals[0]
        occupancy[(1,) * dimensions] = pos_run.abscissa_vals[-1] - crossing_time
    else:
        occupancy = np.histogramdd(pos_run.data.T, bins=edges)[0] / pos_run.fs
    counts = np.stack(
        [
            np.histogramdd(
                np.column_stack(
                    [
                        np.interp(unit, pos_run.abscissa_vals, coordinate)
                        for coordinate in pos_run.data
                    ]
                ),
                bins=edges,
            )[0]
            for unit in spatial.st_run.data
        ]
    )
    enough_dwell = occupancy >= min_duration
    if smooth_before_division:
        smoothed_occupancy = gaussian_filter(
            occupancy, sigma=sigma_bins, mode="constant"
        )
        np.testing.assert_allclose(spatial.smoothed_occupancy, smoothed_occupancy)
        smoothed_counts = gaussian_filter(
            counts, sigma=(0, *sigma_bins), mode="constant"
        )
        expected = np.divide(
            smoothed_counts,
            smoothed_occupancy,
            out=np.zeros_like(counts),
            where=(smoothed_occupancy > 0) & enough_dwell,
        )
    else:
        raw_rates = np.divide(
            counts,
            occupancy,
            out=np.zeros_like(counts),
            where=(occupancy > 0) & enough_dwell,
        )
        expected = gaussian_filter(raw_rates, sigma=(0, *sigma_bins), mode="constant")
    np.testing.assert_allclose(spatial.occupancy, occupancy)
    np.testing.assert_allclose(spatial.ratemap, expected)

    masked = SpatialMap(
        pos,
        spikes,
        smooth_before_division=smooth_before_division,
        interpolate_dwell=interpolate_dwell,
        mask_after_smoothing=True,
        **options,
    )
    valid = (occupancy > 0) & enough_dwell
    final = np.where(valid, expected, 0)
    np.testing.assert_array_equal(masked.occupancy_mask, valid)
    np.testing.assert_allclose(masked.occupancy, occupancy)
    np.testing.assert_allclose(masked.ratemap, final)

    if dimensions < 3:
        map_positions = spatial.map_1d if dimensions == 1 else spatial.map_2d
        generic, _ = map_positions(use_base_class=True)
        np.testing.assert_allclose(generic.ratemap, expected)
        remap = masked.map_1d if dimensions == 1 else masked.map_2d
        generic_masked, _ = remap(use_base_class=True)
        np.testing.assert_allclose(generic_masked.ratemap, final)

    if dimensions == 1 and min_duration == 0 and smooth_before_division:
        rate_smoothed = SpatialMap(
            pos,
            spikes,
            interpolate_dwell=interpolate_dwell,
            smooth_before_division=False,
            **options,
        )
        assert spatial.ratemap[0, 0] < rate_smoothed.ratemap[0, 0]


@pytest.mark.parametrize("dimensions", [1, 2, 3])
@pytest.mark.parametrize("smooth_before_division", [False, True])
def test_masked_smoothing_keeps_silent_unit_silent(
    dimensions: int, smooth_before_division: bool
) -> None:
    source = _make_map(dimensions, (0, 5), 1)
    first, last = source.st.data
    spikes = nel.SpikeTrainArray([first, np.array([]), last], fs=20000)
    spatial = SpatialMap(
        source.pos,
        spikes,
        speed_thres=0,
        s_binsize=1,
        tuning_curve_sigma=1,
        smooth_before_division=smooth_before_division,
        mask_after_smoothing=True,
    )
    assert spatial.ratemap[0].max() > 0
    assert not spatial.ratemap[1].any()
    assert spatial.ratemap[2].max() > 0


@pytest.mark.parametrize("min_duration", [0, 0.05])
def test_final_mask_is_opt_in_with_positive_background(min_duration: float) -> None:
    spatial = _make_map(2, (0, 5), 1)
    options = dict(
        speed_thres=0,
        s_binsize=1,
        tuning_curve_sigma=0,
        min_duration=min_duration,
        minbgrate=0.3,
    )
    default = SpatialMap(spatial.pos, spatial.st, **options)
    masked = SpatialMap(spatial.pos, spatial.st, mask_after_smoothing=True, **options)
    valid = default.occupancy > 0
    assert (~valid).any()
    assert np.all(default.ratemap[:, ~valid] == 0.3)
    assert np.all(masked.ratemap[:, ~valid] == 0)
    np.testing.assert_array_equal(masked.ratemap[:, valid], default.ratemap[:, valid])


@pytest.mark.parametrize("inplace", [False, True])
def test_explicit_smooth_respects_occupancy_mask(inplace: bool) -> None:
    source = _make_map(2, (0, 5), 1, continuous=True)
    spatial = SpatialMap(
        source.pos,
        source.st,
        speed_thres=0,
        s_binsize=1,
        tuning_curve_sigma=0,
        mask_after_smoothing=True,
    )
    before = spatial.ratemap.copy()
    expected = gaussian_filter(before, sigma=(0, 1, 1))
    expected[:, ~spatial.occupancy_mask] = 0
    tc = spatial.smooth(sigma=1, inplace=inplace)
    np.testing.assert_allclose(tc.ratemap, expected)
    np.testing.assert_allclose(spatial.ratemap, expected if inplace else before)


@pytest.mark.parametrize("dimensions", [1, 2, 3])
def test_spike_map_options_preserve_continuous_maps(dimensions: int) -> None:
    options = {"continuous": True, "dimension_bounds": True, "sigma": 1.25}
    original = _make_map(dimensions, (0, 4.5), 2.5, **options)
    opted_in = _make_map(
        dimensions,
        (0, 4.5),
        2.5,
        smooth_before_division=True,
        interpolate_dwell=True,
        **options,
    )
    np.testing.assert_array_equal(opted_in.occupancy, original.occupancy)
    np.testing.assert_array_equal(opted_in.ratemap, original.ratemap)


@pytest.mark.parametrize("sigma", [0, 1])
@pytest.mark.parametrize("smooth_before_division", [False, True])
def test_interpolated_dwell_retains_spikes_with_either_smoothing_order(
    sigma: float, smooth_before_division: bool
) -> None:
    timestamps = np.arange(200) / 40
    pos = nel.AnalogSignalArray(
        np.repeat([0.25, 8.25], [100, 100]), timestamps=timestamps, fs=40
    )
    transition_spike = (timestamps[99] + timestamps[100]) / 2
    spikes = nel.SpikeTrainArray([timestamps[50], transition_spike], fs=20000)
    spatial = SpatialMap(
        pos,
        spikes,
        speed_thres=0,
        s_binsize=1,
        tuning_curve_sigma=sigma,
        min_duration=0,
        minbgrate=0,
        smooth_before_division=smooth_before_division,
        interpolate_dwell=True,
    )

    assert spatial.st_run.n_events == 2
    pos_run = spatial.pos[spatial.run_epochs]
    elapsed = timestamps[100] - timestamps[99]
    occupancy = np.full(9, elapsed / 8)
    occupancy[0] = timestamps[99] - pos_run.abscissa_vals[0] + 0.75 * elapsed / 8
    occupancy[-1] = pos_run.abscissa_vals[-1] - timestamps[100] + 0.25 * elapsed / 8
    np.testing.assert_allclose(spatial.occupancy, occupancy)
    counts = np.zeros_like(occupancy)
    counts[[0, 4]] = 1
    if smooth_before_division:
        expected = gaussian_filter(counts, sigma=sigma) / gaussian_filter(
            occupancy, sigma=sigma
        )
    else:
        expected = gaussian_filter(counts / occupancy, sigma=sigma)
    np.testing.assert_allclose(spatial.ratemap[0], expected)

    sample_map = SpatialMap(
        pos,
        spikes,
        speed_thres=0,
        s_binsize=1,
        tuning_curve_sigma=sigma,
        min_duration=0,
        smooth_before_division=smooth_before_division,
    )
    sampled = np.histogram(pos_run.data[0], bins=sample_map.x_edges)[0] / pos_run.fs
    np.testing.assert_array_equal(sample_map.occupancy, sampled)
    if smooth_before_division and sigma > 0:
        # The transition spike has no sample-count occupancy and cannot
        # enter the independently smoothed spike count.
        counts[4] = 0
        smoothed_dwell = gaussian_filter(sampled, sigma=sigma)
        np.testing.assert_allclose(
            sample_map.ratemap[0],
            gaussian_filter(counts, sigma=sigma) / smoothed_dwell,
        )


def test_interpolated_map_uses_spike_times_without_sampling_rate() -> None:
    t = np.arange(10) / 10
    pos = nel.AnalogSignalArray(t * 4, timestamps=t, fs=10)
    units = [np.array([0.05, 0.36, 0.88]), np.array([])]
    st = nel.SpikeTrainArray(timestamps=units, fs=20000, support=pos.support)
    edges = [np.arange(5)]
    fit = NDimensionalBinner().create_nd_tuning_curve
    _, dwell, rates = fit(units, pos, edges, interpolate_dwell=True)
    _, expected_dwell, expected_rates = fit(st, pos, edges, interpolate_dwell=True)
    np.testing.assert_array_equal(dwell, expected_dwell)
    np.testing.assert_array_equal(rates, expected_rates)
    with pytest.raises(ValueError, match="interpolate_dwell"):
        fit(units, pos, edges)
    _, tuple_dwell, tuple_rates = fit(tuple(units), pos, edges, interpolate_dwell=True)
    np.testing.assert_array_equal(tuple_dwell, expected_dwell)
    np.testing.assert_array_equal(tuple_rates, expected_rates)
    with pytest.raises(ValueError, match="interpolate_dwell"):
        fit(tuple(units), pos, edges)


def test_interpolated_dwell_does_not_bridge_tracking_gaps() -> None:
    timestamps = np.r_[np.arange(10), np.arange(20, 30)] / 40
    pos = nel.AnalogSignalArray(
        np.repeat([0.25, 3.25], [10, 10]), timestamps=timestamps, fs=40
    )
    spikes = nel.SpikeTrainArray([timestamps[3], timestamps[-3]], fs=20000)
    spatial = SpatialMap(
        pos,
        spikes,
        speed_thres=0,
        s_binsize=1,
        tuning_curve_sigma=0,
        min_duration=0,
        interpolate_dwell=True,
    )
    np.testing.assert_array_equal(spatial.occupancy[1:3], 0)
    assert np.all(spatial.occupancy[[0, 3]] > 0)


def test_interpolated_dwell_splits_at_distinct_crossings_on_each_axis() -> None:
    timestamps = np.arange(6) / 40
    pos = nel.AnalogSignalArray(
        np.repeat(np.array([[1, 9], [5, 1]], dtype=np.uint16), 3, axis=1),
        timestamps=timestamps,
        fs=40,
    )
    spike = timestamps[2] + 0.5 / 40
    spatial = SpatialMap(
        pos,
        nel.SpikeTrainArray([spike], fs=20000),
        speed_thres=0,
        s_binsize=4,
        x_minmax=[0, 12],
        y_minmax=[0, 8],
        tuning_curve_sigma=0,
        min_duration=0,
        interpolate_dwell=True,
    )

    expected = np.array([[0.125, 2.25], [0.5, 0], [2.125, 0]]) / 40
    np.testing.assert_allclose(spatial.occupancy, expected)
    rates = np.zeros_like(expected)
    rates[1, 0] = 1 / expected[1, 0]
    np.testing.assert_allclose(spatial.ratemap[0], rates)


def test_interpolated_spike_at_bin_edge_follows_path_at_turn() -> None:
    timestamps = np.arange(5) / 40
    pos = nel.AnalogSignalArray(
        [0.25, 0.25, 1, 0.25, 0.25], timestamps=timestamps, fs=40
    )
    spatial = SpatialMap(
        pos,
        nel.SpikeTrainArray([timestamps[2]], fs=20000),
        x_minmax=[0, 2],
        speed_thres=0,
        s_binsize=1,
        tuning_curve_sigma=0,
        min_duration=0,
        interpolate_dwell=True,
    )
    np.testing.assert_allclose(spatial.occupancy, [0.1, 0])
    np.testing.assert_allclose(spatial.ratemap[0], [10, 0])


def test_interpolated_spike_at_corner_uses_a_traversed_bin() -> None:
    timestamps = np.arange(4) / 32
    pos = nel.AnalogSignalArray(
        np.repeat([[0.1, 1.9], [0.2, 1.8]], 2, axis=1), timestamps=timestamps, fs=32
    )
    spatial = SpatialMap(
        pos,
        nel.SpikeTrainArray([(timestamps[1] + timestamps[2]) / 2], fs=20000),
        speed_thres=0,
        s_binsize=1,
        tuning_curve_sigma=0,
        min_duration=0,
        interpolate_dwell=True,
    )
    np.testing.assert_allclose(spatial.occupancy, np.eye(2) * 1.5 / 32)
    np.testing.assert_allclose(spatial.ratemap[0], [[0, 0], [0, 32 / 1.5]])


def test_interpolated_dwell_covers_union_of_overlapping_epochs() -> None:
    timestamps = np.arange(80) / 40
    pos = nel.AnalogSignalArray(
        np.ones(80) * 0.25,
        timestamps=timestamps,
        fs=40,
        support=nel.EpochArray([[0, timestamps[-1]], [0.3, 0.5]]),
    )
    spatial = SpatialMap(
        pos,
        nel.SpikeTrainArray([0.8], fs=20000),
        speed_thres=0,
        s_binsize=1,
        tuning_curve_sigma=0,
        min_duration=0,
        interpolate_dwell=True,
    )
    np.testing.assert_allclose(spatial.occupancy, [timestamps[-1]])
    np.testing.assert_allclose(spatial.ratemap[0], [1 / timestamps[-1]])


def test_interpolated_dwell_supports_empty_automatic_bins() -> None:
    timestamps = np.arange(8) / 40
    pos = nel.AnalogSignalArray(np.ones(8), timestamps=timestamps, fs=40)
    spatial = SpatialMap(
        pos,
        nel.SpikeTrainArray([timestamps[2]], fs=20000),
        speed_thres=0,
        s_binsize=1,
        tuning_curve_sigma=0,
        interpolate_dwell=True,
    )
    assert spatial.occupancy.size == 0
    assert spatial.ratemap.shape == (1, 0)


@pytest.mark.parametrize("dimensions", [1, 2])
def test_find_fields_with_default_size_limits(dimensions: int) -> None:
    spatial = _make_map(dimensions, (0, 5), 1)
    spatial.find_fields()
    assert spatial.tc.field_mask.shape == spatial.ratemap.shape
    assert spatial.tc.n_fields.shape == (2,)


@pytest.mark.parametrize("detect_fields", [False, True])
def test_mat_export_optional_fields(tmp_path, detect_fields: bool) -> None:
    spatial = _make_map(2, (0, 5), 1)
    spatial.speed = nel.AnalogSignalArray(
        np.ones(80), timestamps=spatial.pos.abscissa_vals, fs=40
    )
    if detect_fields:
        spatial.find_fields()
    spatial.save_mat_file(str(tmp_path))
    path = tmp_path / f"{tmp_path.name}.ratemap.firingRateMap.mat"
    saved = loadmat(path, simplify_cells=True)["firingRateMap"]
    np.testing.assert_array_equal(np.stack(saved["map"]), spatial.ratemap)
    assert ("field" in saved) == detect_fields
    if detect_fields:
        np.testing.assert_array_equal(np.stack(saved["field"]), spatial.tc.field_mask)


@pytest.mark.parametrize(
    "option, value",
    [
        ("s_binsize", [0, 1]),
        ("s_binsize", np.inf),
        ("tuning_curve_sigma", [-1, 2]),
        ("tuning_curve_sigma", np.nan),
        ("dim_minmax", [[0, 5], [5, 1]]),
        ("x_minmax", [0, np.inf]),
    ],
)
def test_invalid_spatial_parameters(option, value) -> None:
    spatial = _make_map(2, (0, 5), 1)
    with pytest.raises(ValueError, match="s_binsize|tuning_curve_sigma|bounds"):
        SpatialMap(spatial.pos, spatial.st, speed_thres=0, **{option: value})


def test_unsupported_field_and_export_dimensions(tmp_path) -> None:
    spatial = _make_map(3, (0, 5), 1)
    with pytest.raises(ValueError, match="1D and 2D"):
        spatial.find_fields()
    with pytest.raises(ValueError, match="only 2D"):
        spatial.save_mat_file(str(tmp_path))


def test_missing_position_axis() -> None:
    spatial = _make_map(2, (0, 5), 1)
    spatial.pos.data[1] = np.nan
    with pytest.raises(ValueError, match="position dimension"):
        SpatialMap(spatial.pos, spatial.st, speed_thres=0)


def test_remapping_a_spatial_map_pickled_before_count_smoothing() -> None:
    spatial = _make_map(1, (0, 4.5), 2.5, sigma=1.25)
    del spatial.smooth_before_division
    del spatial.interpolate_dwell
    del spatial.mask_after_smoothing
    del spatial._raw_occupancy
    restored = pickle.loads(pickle.dumps(spatial))

    remapped, _ = restored.map_1d()
    np.testing.assert_array_equal(restored.occupancy, spatial.tc.occupancy)
    np.testing.assert_allclose(remapped.ratemap, spatial.ratemap)


def test_anisotropic_bins_keep_independent_axis_coordinates() -> None:
    inputs = _make_map(2, (0, 4.5), 2.5)
    spatial = SpatialMap(
        inputs.pos,
        inputs.st,
        s_binsize=[2.5, 4],
        dim_minmax=[[0, 4.5], [-3, 6.3]],
        speed_thres=0,
        tuning_curve_sigma=0,
        min_duration=0,
    )
    tc = spatial.tc
    np.testing.assert_allclose(tc.xbins, [0, 2.5, 5])
    np.testing.assert_allclose(tc.ybins, [-3, 1, 5, 9])
    np.testing.assert_allclose(tc.xbin_centers, [1.25, 3.75])
    np.testing.assert_allclose(tc.ybin_centers, [-1, 3, 7])
    expected = gaussian_filter(
        tc.ratemap, sigma=(0, 1.25 / 2.5, 1.25 / 4), mode="reflect"
    )
    np.testing.assert_allclose(tc.smooth(sigma=1.25).ratemap, expected)


@pytest.mark.parametrize("dimensions", [1, 2])
def test_default_and_generic_binners_agree_on_coordinates(dimensions: int) -> None:
    spatial = _make_map(dimensions, (0, 4.5), 2.5)
    generic, _ = (
        spatial.map_1d(use_base_class=True)
        if dimensions == 1
        else spatial.map_2d(use_base_class=True)
    )
    if dimensions == 1:
        np.testing.assert_allclose(generic.bins, spatial.tc.bins)
    else:
        np.testing.assert_allclose(generic.xbins, spatial.xbins)
        np.testing.assert_allclose(generic.ybins, spatial.ybins)
    np.testing.assert_allclose(generic.ratemap, spatial.ratemap)
    np.testing.assert_array_equal(generic.occupancy, spatial.occupancy)


def test_nd_binner_keeps_histogram_coordinates() -> None:
    spatial = _make_map(3, (0, 4.5), 2.5, dimension_bounds=True)
    for edges in spatial.tc.bins:
        np.testing.assert_allclose(edges, [0, 2.5, 5])
