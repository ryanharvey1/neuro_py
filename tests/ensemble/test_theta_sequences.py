from dataclasses import replace

import nelpy as nel
import numpy as np
import pandas as pd
import pytest

from neuro_py.ensemble import (
    ThetaSequenceConfig,
    ThetaSequenceDecoder,
    analyze_theta_sequences,
    weighted_correlation,
    weighted_regression_2d,
)
from neuro_py.ensemble.theta_sequences import _counts, _coverage, _moments, _windows


@pytest.fixture
def linear_session() -> tuple:
    timestamps = np.arange(0, 20, 0.01)
    position = (timestamps % 5) * 24
    position[timestamps % 5 > 4.85] = np.nan
    cycles = np.array([[1.94, 2.06], [2.18, 2.30], [4.80, 4.92]])
    fields = np.linspace(23, 76, 18)
    spikes = []
    for field in fields:
        # Identical training passes and a time-compressed progression at x=48.
        train = np.concatenate(
            [start + field / 24 + np.array([-0.01, 0, 0.01]) for start in (5, 10, 15)]
        )
        local = np.array([2.20]) if 38 < field < 67 else np.empty(0)
        event = 1.945 + 0.11 * (field - fields[0]) / np.ptp(fields)
        flank = [1.88, 2.12] if 37 < field < 62 else []
        spikes.append(np.sort(np.r_[train, local, event, flank]))
    config = ThetaSequenceConfig(
        bin_step_s=0.020,
        fold_block_s=5,
        n_folds=4,
        map_min_occupancy_s=0.01,
        min_run_s=0.2,
        n_shuffles=39,
        seed=3,
    )
    return timestamps, position, spikes, cycles, config


def test_session_spikes_preserve_fs_and_scores(
    linear_session: tuple,
    caplog: pytest.LogCaptureFixture,
) -> None:
    t, x, spikes, cycles, config = linear_session
    expected = analyze_theta_sequences(
        t, x, spikes, cycles=cycles, config=config, posterior_cycles=[0]
    )
    assert "No sampling rate was specified" not in caplog.text
    support = nel.EpochArray([[0, 20]])
    st = nel.SpikeTrainArray(
        timestamps=spikes + [np.array([])], fs=20000, support=support
    )
    active = st.iloc[:, np.flatnonzero(st.n_spikes)]
    pos = nel.PositionArray(data=x, timestamps=t, fs=100, support=support)
    actual = analyze_theta_sequences(
        positions=pos,
        spike_times=active,
        cycles=nel.EpochArray(cycles),
        config=config,
        posterior_cycles=[0],
    )
    assert actual.spike_fs == 20000
    assert expected.spike_fs is None
    pd.testing.assert_frame_equal(actual.cycles, expected.cycles, check_exact=True)
    np.testing.assert_array_equal(actual.posteriors[0], expected.posteriors[0])
    positional = analyze_theta_sequences(pos, active, cycles=cycles, config=config)
    pd.testing.assert_frame_equal(positional.cycles, expected.cycles, check_exact=True)
    assert ThetaSequenceDecoder(t, x, spikes, spike_fs=25000).spike_fs == 25000
    with pytest.raises(ValueError, match="spike_fs"):
        ThetaSequenceDecoder(t, x, active, spike_fs=25000)
    with pytest.raises(ValueError, match="Omit timestamps"):
        ThetaSequenceDecoder(t, pos, active)


def test_spike_train_support_restricts_maps(linear_session: tuple) -> None:
    t, x, spikes, _, config = linear_session
    window = [[0, 12]]
    st = nel.SpikeTrainArray(
        timestamps=spikes, fs=20000, support=nel.EpochArray(window)
    )
    actual = ThetaSequenceDecoder(t, x, st, config=config)
    clipped = [unit[unit < 12] for unit in spikes]
    expected = ThetaSequenceDecoder(t, x, clipped, epochs=window, config=config)
    assert actual.running_intervals.max() < 12
    np.testing.assert_array_equal(actual.running_intervals, expected.running_intervals)
    assert actual._maps.keys() == expected._maps.keys()
    for key, decoder in expected._maps.items():
        np.testing.assert_array_equal(actual._maps[key].log_rates, decoder.log_rates)


def test_recorded_silence_is_distinct_from_missing_support(
    linear_session: tuple,
) -> None:
    t, x, spikes, _, _ = linear_session
    st = nel.SpikeTrainArray(
        timestamps=spikes, fs=20000, support=nel.EpochArray([[0, 20]])
    )
    silent = st[nel.EpochArray([[3.4, 4.4]])]
    result = analyze_theta_sequences(t, x, silent, cycles=[[3.6, 3.72]])
    assert result.cycles.eligible.item() and result.cycles.n_spikes.item() == 0
    with pytest.raises(ValueError, match="recording support"):
        ThetaSequenceDecoder(t, x, st[nel.EpochArray([[21, 22]])])
    with pytest.raises(ValueError, match="per unit"):
        ThetaSequenceDecoder(t, x, [0.5, 0.6])


@pytest.mark.parametrize("dimensions", [1, 2])
def test_input_forms_match_with_gaps_and_trials(
    linear_session: tuple, dimensions: int
) -> None:
    t, x, spikes, cycles, config = linear_session
    xy = x if dimensions == 1 else np.column_stack((x, x / 3))
    route = (t // 5) % 2 if dimensions == 1 else None
    pos = nel.PositionArray(
        data=xy.T, timestamps=t, fs=100, support=nel.EpochArray([[0, 20]])
    )
    support = nel.EpochArray([[0, 2.2], [2.25, 20]])
    st = nel.SpikeTrainArray(timestamps=spikes, support=support, fs=20000)
    actual = analyze_theta_sequences(
        pos,
        st,
        epochs=[[1, 16]],
        cycles=cycles,
        config=config,
        linear_route=route,
    )
    expected = analyze_theta_sequences(
        t,
        xy,
        tuple(spikes),
        epochs=[[1, 2.2], [2.25, 16]],
        cycles=cycles,
        config=config,
        linear_route=route,
    )
    assert actual.cycles.scorable.iloc[0] and not actual.cycles.eligible.iloc[1]
    pd.testing.assert_frame_equal(actual.cycles, expected.cycles, check_exact=True)
    pd.testing.assert_frame_equal(actual.bins, expected.bins, check_exact=True)


def test_nelpy_positions_and_lfp_respect_support(linear_session: tuple) -> None:
    t, x, spikes, _, _ = linear_session
    support = nel.EpochArray([[0, 2], [2.02, 4]])
    pos = nel.AnalogSignalArray(
        data=np.vstack((x, x / 2)), timestamps=t, fs=100, support=support
    )
    epochs = nel.EpochArray([[0.5, 3.5]])
    decoder = ThetaSequenceDecoder(positions=pos, spike_times=spikes, epochs=epochs)
    runs = decoder.running_intervals
    assert len(runs) == 2
    assert runs[0, 0] >= 0.5 and runs[0, 1] == 2
    assert runs[1, 0] >= 2.02 and runs[1, 1] < 3.5
    signal = np.cos(2 * np.pi * 8 * t)
    full = nel.AnalogSignalArray(data=signal, timestamps=t, fs=100)
    obj = analyze_theta_sequences(t, x, spikes, lfp=full)
    raw = analyze_theta_sequences(t, x, spikes, lfp=(t, signal))
    pd.testing.assert_frame_equal(obj.cycles, raw.cycles, check_exact=True)
    lfp = nel.AnalogSignalArray(data=signal, timestamps=t, fs=100, support=support)
    result = analyze_theta_sequences(positions=pos, spike_times=spikes, lfp=lfp)
    first = t <= 2
    reference = analyze_theta_sequences(t, x, spikes, lfp=(t[first], signal[first]))
    np.testing.assert_array_equal(
        result.cycles.query("stop <= 2").start, reference.cycles.start
    )
    assert (result.cycles.stop < 2).any() and (result.cycles.start > 2).any()
    assert not ((result.cycles.start < 2) & (result.cycles.stop > 2)).any()
    with pytest.raises(ValueError, match="single LFP channel"):
        analyze_theta_sequences(t, x, spikes, lfp=pos)
    with pytest.raises(
        ValueError, match=f"expected {pos.n_samples} after position support"
    ):
        analyze_theta_sequences(pos, spikes, head_direction=t, cycles=[])
    linear = nel.PositionArray(data=x, timestamps=t, fs=100, support=support)
    with pytest.raises(
        ValueError, match=f"expected {linear.n_samples} after position support"
    ):
        ThetaSequenceDecoder(linear, spikes, linear_route=t)
    outside = nel.EpochArray([[30, 40]])
    with pytest.raises(ValueError, match="Supply increasing timestamps"):
        ThetaSequenceDecoder(linear[outside], spikes)
    empty_lfp = analyze_theta_sequences(t, x, spikes, lfp=lfp[outside])
    assert empty_lfp.cycles.empty


def test_linear_sequence_uses_held_out_map_and_scores_both_centers(
    linear_session: tuple,
) -> None:
    timestamps, position, spikes, cycles, config = linear_session
    result = analyze_theta_sequences(
        timestamps,
        position,
        spikes,
        cycles=cycles,
        config=config,
        posterior_cycles=[0, 1],
    )
    sweep, sparse, broken = result.cycles.itertuples(index=False)
    assert sweep.scorable and sweep.sequence_r > 0.85 and sweep.order_p_value <= 0.05
    assert sweep.displacement_cm > 30 and sweep.tracked_displacement_cm < 3
    assert sweep.center_error_cm < 5
    assert sweep.decoded_late_ahead_cm - sweep.tracked_late_ahead_cm == pytest.approx(
        -sweep.center_ahead_bias_cm,
    )
    assert sweep.decoded_late_ahead_cm - sweep.decoded_early_ahead_cm == pytest.approx(
        sweep.ahead_change_cm,
    )
    assert sparse.status == "too_little_coverage"
    assert np.isnan(result.posteriors[1]).all(axis=1).sum() == 5
    assert broken.status == "outside_running"
    assert np.allclose(result.posteriors[0].sum(axis=1), 1)
    # Adding spikes inside the tested cycle never changes its held-out origin.
    changed = [np.r_[unit, np.repeat(2.04, 10)] for unit in spikes]
    rerun = analyze_theta_sequences(
        timestamps, position, changed, cycles=cycles, config=config
    )
    assert rerun.cycles.loc[0, "decoded_x_cm"] == sweep.decoded_x_cm


def test_overlap_and_equal_cycle_windows_stay_inside_cycle(
    linear_session: tuple,
) -> None:
    t, x, spikes, cycles, config = linear_session
    overlap = analyze_theta_sequences(
        t,
        x,
        spikes,
        cycles=cycles,
        config=replace(config, bin_step_s=0.005),
    )
    fixed = analyze_theta_sequences(
        t,
        x,
        spikes,
        cycles=cycles,
        config=replace(config, bins_per_cycle=6),
    )
    part = overlap.bins[overlap.bins.cycle_id == 0]
    assert len(part) == 21
    assert part.start.min() == cycles[0, 0] and part.stop.max() == cycles[0, 1]
    assert overlap.cycles.loc[0, "sequence_r"] > 0.85
    assert len(fixed.bins[fixed.bins.cycle_id == 0]) == 6


@pytest.mark.parametrize("dimensions", [1, 2])
def test_continuous_decode_matches_cycle_posteriors(
    linear_session: tuple, dimensions: int
) -> None:
    t, x, spikes, cycles, config = linear_session
    config = replace(config, n_shuffles=0, bin_step_s=0.005)
    position = x if dimensions == 1 else np.column_stack((x, x * 0.4))
    fitted = ThetaSequenceDecoder(t, position, spikes, config=config)
    cycle = analyze_theta_sequences(
        t, position, spikes, cycles=cycles, config=config, posterior_cycles=[0]
    )
    start, stop = cycles[0]
    continuous = fitted.decode_continuous(start, stop, reference_s=(start + stop) / 2)
    assert continuous.supported.all()
    assert np.allclose(continuous.posterior, cycle.posteriors[0], equal_nan=True)
    assert np.allclose(
        continuous.times, cycle.bins.loc[cycle.bins.cycle_id == 0, "time"]
    )
    assert continuous.tracked_position.shape == (len(continuous.times), dimensions)


def test_continuous_windows_preserve_tracking_gaps_and_empty_bins(
    linear_session: tuple,
) -> None:
    t, x, spikes, _, config = linear_session
    fitted = ThetaSequenceDecoder(t, x, spikes, config=config)
    starts = np.array([[1.945, 2.24], [4.83, -1]])
    result = fitted.decode_windows(starts, starts + 0.025, reference_s=[[2], [4.84]])
    assert result.spike_count.shape == starts.shape
    assert result.posterior.shape[:2] == starts.shape
    assert np.array_equal(result.supported, [[True, True], [False, False]])
    assert np.isnan(result.posterior[0, 1]).all()  # Supported but spike-free.
    assert np.isnan(result.posterior[1]).all()
    assert fitted.decode_continuous(1.0, 1.01).posterior.shape[0] == 0
    assert fitted.place_field_peaks(2).shape == (len(spikes), 1)
    speed = fitted.smoothed_speed_cm_s
    assert speed.shape == t.shape
    inside = (t >= 1.0) & (t <= 2.0)
    assert np.all(speed[inside] >= config.run_speed_cm_s)
    speed[inside] = 0
    assert np.all(fitted.smoothed_speed_cm_s[inside] >= config.run_speed_cm_s)


def test_place_field_peaks_can_be_restricted_to_sampled_2d_bins(
    linear_session: tuple,
) -> None:
    t, x, spikes, _, config = linear_session
    decoder = ThetaSequenceDecoder(
        t, np.column_stack((x, x * 0.4)), spikes, config=config
    )
    global_peaks = decoder.place_field_peaks(2.0)
    assert len(np.unique(global_peaks, axis=0)) > 1
    x_axis, y_axis = decoder.spatial_axes
    peak_x, peak_y = global_peaks[0]
    mask = (x_axis[:, None] == peak_x) & (y_axis[None, :] == peak_y)
    local_peaks = decoder.place_field_peaks(2.0, spatial_mask=mask)
    np.testing.assert_array_equal(
        local_peaks, np.tile([peak_x, peak_y], (len(spikes), 1))
    )
    assert np.isnan(
        decoder.place_field_peaks(2.0, spatial_mask=np.zeros_like(mask))
    ).all()
    with pytest.raises(ValueError, match="spatial_mask"):
        decoder.place_field_peaks(2.0, spatial_mask=mask.ravel())


def test_continuous_windows_cannot_mix_held_out_blocks(linear_session: tuple) -> None:
    t, x, spikes, _, config = linear_session
    fitted = ThetaSequenceDecoder(
        t, x, spikes, config=replace(config, fold_block_s=2.5)
    )
    result = fitted.decode_windows([2.48, 2.49, 2.5], [2.5, 2.51, 2.52])
    assert np.array_equal(result.supported, [True, False, True])


def test_default_decoder_trains_on_the_task_and_ignores_fold_edges(
    linear_session: tuple,
) -> None:
    t, x, spikes, _, _ = linear_session
    task = t < 4.5
    spikes = [np.r_[unit[unit < 4.5], 2.5] for unit in spikes]
    config = ThetaSequenceConfig(fold_block_s=2.5)
    fitted = ThetaSequenceDecoder(t[task], x[task], spikes, config=config)
    continuous = fitted.decode_windows([2.49], [2.51])
    cycles = analyze_theta_sequences(
        t[task],
        x[task],
        spikes,
        cycles=[[2.43, 2.55]],
        config=config,
        posterior_cycles=[0],
    )

    assert fitted.running_intervals.shape == (1, 2)
    assert continuous.supported[0] and np.isclose(continuous.posterior[0].sum(), 1)
    assert cycles.cycles.loc[0, "fold"] == 0
    assert np.isfinite(cycles.posteriors[0]).any()


def test_cycle_can_end_at_a_fold_boundary(linear_session: tuple) -> None:
    t, x, spikes, _, config = linear_session
    result = analyze_theta_sequences(
        t,
        x,
        spikes,
        cycles=[[2.38, 2.5]],
        config=replace(config, fold_block_s=2.5),
    )
    assert result.cycles.loc[0, "fold"] == 0


def test_exact_fold_edge_uses_the_next_fold(linear_session: tuple) -> None:
    t, x, spikes, _, config = linear_session
    edge = 0.4 + 0.3
    fitted = ThetaSequenceDecoder(
        t + 0.4,
        x,
        [np.r_[s + 0.4, edge + 0.04] for s in spikes],
        config=replace(config, fold_block_s=0.3),
    )
    result = fitted.decode_windows(
        [edge, edge], [edge + 0.12, edge + 0.12], reference_s=[edge, edge + 0.01]
    )
    assert result.supported.all() and np.isfinite(result.posterior).all()
    np.testing.assert_array_equal(result.posterior[0], result.posterior[1])


def test_population_triggers_use_one_calibrated_phase_for_eligible_cycles(
    linear_session: tuple,
) -> None:
    t, x, spikes, cycles, config = linear_session
    cycles = cycles.copy()
    cycles[1, 1] = 2.34
    anchor = [
        np.array([cycles[0, 0] + 0.76 * np.ptp(cycles[0]), 2.31, 4.81])
        for _ in range(5)
    ]
    fitted = ThetaSequenceDecoder(t, x, spikes, config=config)
    triggers = fitted.population_triggers(
        cycles,
        calibration_cycles=cycles[[0, 2]],
        spike_times=anchor,
    )
    assert triggers.n_calibration_cycles == 1
    assert triggers.phase_fraction == pytest.approx(0.76, abs=1 / 36)
    assert triggers.times[:2] == pytest.approx(
        cycles[:2, 0] + triggers.phase_fraction * np.ptp(cycles[:2], axis=1),
    )
    assert np.isnan(triggers.times[2])
    assert len(triggers.firing_rate_hz_per_unit) == 36


def test_trigger_alignment_preserves_cycle_windows_and_scores(
    linear_session: tuple,
) -> None:
    t, x, spikes, cycles, config = linear_session
    config = replace(config, n_shuffles=0)
    first = analyze_theta_sequences(t, x, spikes, cycles=cycles, config=config)
    second = analyze_theta_sequences(
        t,
        x,
        spikes,
        cycles=cycles,
        config=config,
        anchor_spike_times=[np.array([2.035])],
        trigger_calibration_cycles=cycles[:1],
    )
    anchor = second.cycles.loc[0, "trigger"]
    assert second.population_triggers is not None
    assert second.population_triggers.n_calibration_cycles == 1
    assert second.cycles.loc[0, "start"] == cycles[0, 0]
    assert second.cycles.loc[0, "stop"] == cycles[0, 1]
    assert second.cycles.loc[0, "sequence_r"] == first.cycles.loc[0, "sequence_r"]
    frames = second.bins.loc[second.bins.cycle_id == 0]
    assert np.allclose(frames.time_from_trigger, frames.time - anchor)


def test_population_triggers_return_missing_for_silent_calibration(
    linear_session: tuple,
) -> None:
    t, x, spikes, cycles, config = linear_session
    fitted = ThetaSequenceDecoder(t, x, spikes, config=config)
    triggers = fitted.population_triggers(cycles, spike_times=[np.empty(0)])
    assert triggers.n_calibration_cycles == 2
    assert np.isnan(triggers.phase_fraction) and np.isnan(triggers.times).all()


@pytest.mark.parametrize("step", [0.02, 0.005])
def test_trigger_scoring_centers_windows_on_the_peak(
    linear_session: tuple, step: float
) -> None:
    t, x, spikes, cycles, config = linear_session
    result = analyze_theta_sequences(
        t,
        x,
        spikes,
        cycles=cycles,
        config=replace(config, n_shuffles=0, bin_step_s=step, align_to_trigger=True),
        anchor_spike_times=[np.array([2.035])],
        trigger_calibration_cycles=cycles[:1],
    )
    frames = result.bins.query("cycle_id == 0")
    offsets = frames.time_from_trigger.to_numpy()
    assert np.isclose(offsets, 0).any()
    assert np.allclose(np.diff(offsets), step)
    assert frames.start.min() >= cycles[0, 0]
    assert frames.stop.max() <= cycles[0, 1]
    assert frames.start.min() > cycles[0, 0]


def test_trigger_scoring_marks_unavailable_reference(linear_session: tuple) -> None:
    t, x, spikes, cycles, config = linear_session
    result = analyze_theta_sequences(
        t,
        x,
        spikes,
        cycles=cycles,
        config=replace(config, n_shuffles=0, align_to_trigger=True),
        anchor_spike_times=[np.empty(0)],
    )
    assert result.cycles.loc[0, "status"] == "no_population_trigger"
    assert result.bins.empty


@pytest.mark.parametrize("origin", [0, 1e6])
def test_population_triggers_return_missing_for_flat_calibration(
    linear_session: tuple, origin: float
) -> None:
    t, x, spikes, _, config = linear_session
    fitted = ThetaSequenceDecoder(
        t + origin, x, [s + origin for s in spikes], config=config
    )
    cycles = np.array([[1.3, 1.418], [2.4, 2.555], [4.3, 4.487]]) + origin
    phase_centers = (np.arange(36) + 0.5) / 36
    phase_spikes = cycles[:, :1] + (cycles[:, 1:] - cycles[:, :1]) * phase_centers
    triggers = fitted.population_triggers(cycles, spike_times=[phase_spikes.ravel()])

    assert np.ptp(triggers.firing_rate_hz_per_unit) == 0
    assert np.isnan(triggers.phase_fraction)
    assert np.isnan(triggers.times).all()


def test_windows_count_shared_edges_once_and_coverage_uses_union() -> None:
    left, right = _windows(1.0, 1.12, ThetaSequenceConfig(bin_step_s=0.020))
    spikes = [np.r_[left, right[-1]]]
    assert np.array_equal(_counts(spikes, left, right).ravel(), np.ones(6))
    assert _coverage(np.ones(6, dtype=bool), left, right, 0.12) == pytest.approx(1)
    overlap = _windows(1.0, 1.12, ThetaSequenceConfig(bin_step_s=0.005))
    valid = np.zeros(len(overlap[0]), dtype=bool)
    valid[[0, 1, -1]] = True
    assert _coverage(valid, *overlap, 0.12) == pytest.approx(0.045 / 0.12)


def test_default_scores_with_overlapping_windows_from_saved_cycle_start() -> None:
    config = ThetaSequenceConfig()
    left, right = _windows(10.0, 10.123, config, trigger=None)
    assert not config.align_to_trigger
    assert left[0] == pytest.approx(10.0)
    assert np.diff(left) == pytest.approx(np.full(len(left) - 1, 0.005))
    assert right - left == pytest.approx(np.full(len(left), 0.020))
    assert right[-1] == pytest.approx(10.120)


def test_phase_subset_keeps_full_cycle_center(linear_session: tuple) -> None:
    t, x, spikes, cycles, config = linear_session
    result = analyze_theta_sequences(
        t,
        x,
        spikes,
        cycles=cycles,
        config=replace(config, score_fraction=(0.5, 1), min_active_units=3),
    )
    row = result.cycles.iloc[0]
    frames = result.bins[result.bins.cycle_id == 0]
    assert row.center == pytest.approx(2)
    assert row.tracked_x_cm == pytest.approx(48)
    assert row.sequence_r > 0.75
    assert frames.start.to_numpy() == pytest.approx([2, 2.02, 2.04])


def test_flanking_center_is_robust_to_a_tracking_offset_inside_cycle(
    linear_session: tuple,
) -> None:
    t, x, spikes, cycles, config = linear_session
    baseline = analyze_theta_sequences(t, x, spikes, cycles=cycles, config=config)
    corrupted = x.copy()
    corrupted[(t >= cycles[0, 0]) & (t < cycles[0, 1])] += 8
    shifted = analyze_theta_sequences(
        t, corrupted, spikes, cycles=cycles, config=config
    )
    before, after = baseline.cycles.iloc[0], shifted.cycles.iloc[0]
    assert after.tracked_x_cm - before.tracked_x_cm == pytest.approx(8)
    assert after.decoded_x_cm == pytest.approx(before.decoded_x_cm)
    assert after.ahead_change_cm == pytest.approx(before.ahead_change_cm)


def test_2d_sequence_keeps_posterior_and_rotation(linear_session: tuple) -> None:
    t, x, spikes, cycles, config = linear_session
    xy = np.column_stack((x, 10 + x * 0.4))
    result = analyze_theta_sequences(
        t,
        xy,
        spikes,
        cycles=cycles,
        head_direction=np.zeros(len(t)),
        config=replace(config, cycle_duration_s=(0.07, 0.21)),
        posterior_cycles=[0],
    )
    row = result.cycles.iloc[0]
    assert row.sequence_r2 > 0.7
    assert row.sweep_angle_rad == pytest.approx(np.arctan(0.4), abs=0.08)
    assert row.lateral_change_cm > 12
    assert row.decoded_late_lateral_cm - row.tracked_late_lateral_cm == pytest.approx(
        -row.center_lateral_bias_cm,
    )
    assert result.posteriors[0].shape == (
        6,
        *(len(axis) for axis in result.spatial_axes),
    )


def test_compact_scores_match_existing_posterior_scores() -> None:
    rng = np.random.default_rng(42)
    posterior = rng.uniform(size=(7, 4, 5))
    posterior /= posterior.sum(axis=(1, 2), keepdims=True)
    t = np.array([0, 0.015, 0.020, 0.035, 0.046, 0.065, 0.070])
    x, y = np.linspace(-5, 10, 4), np.linspace(3, 15, 5)
    coordinates = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)
    _, _, velocity, score = _moments(posterior.reshape(len(t), -1), t, coordinates)
    expected, _, _, vx, vy, _, _ = weighted_regression_2d(
        posterior.transpose(1, 2, 0), x, y, t
    )
    assert score == pytest.approx(expected)
    assert velocity == pytest.approx([vx, vy])
    spatial = posterior.sum(axis=2)
    _, _, vx, rsq = _moments(spatial, t, x[:, None])
    assert np.sign(vx[0]) * np.sqrt(rsq) == pytest.approx(
        weighted_correlation(spatial.T, t, x)
    )


@pytest.mark.parametrize("dimensions", [1, 2])
def test_posterior_moments_are_translation_invariant(dimensions: int) -> None:
    posterior = np.array([[0.8, 0.2, 0], [0.2, 0.6, 0.2], [0, 0.2, 0.8]])
    times = np.arange(3.0)
    coords = np.column_stack((times, times * 2))[:, :dimensions]
    offset = 1e9
    means, spread, velocity, score = _moments(posterior, times, coords)
    shifted = _moments(posterior, times, coords + offset)
    np.testing.assert_allclose(shifted[0] - offset, means, atol=1e-7)
    np.testing.assert_allclose(shifted[1], spread)
    np.testing.assert_allclose(shifted[2], velocity)
    assert shifted[3] == pytest.approx(score)


def test_lfp_skips_segments_shorter_than_filter_padding(linear_session: tuple) -> None:
    t, x, spikes, _, config = linear_session
    lfp_t = np.arange(100) / 10
    lfp = np.cos(2 * np.pi * lfp_t)
    lfp[15:25] = np.nan
    result = analyze_theta_sequences(
        t,
        x,
        spikes,
        lfp=(lfp_t, lfp),
        config=replace(config, n_shuffles=0, theta_band_hz=(0.7, 1.5)),
    )
    assert len(result.cycles) > 2
    assert (result.cycles.start >= lfp_t[25]).all()
    assert result.cycles.duration.median() == pytest.approx(1.0, abs=0.05)


def test_maps_interpolate_spikes_and_dwell_before_applying_minimum_dwell() -> None:
    t = np.array([0, 0.04, 0.08, 0.12])
    x = np.array([0, 10, 20, 30])
    spikes = [[0.03], [], [0.07], [0.11]]
    config = ThetaSequenceConfig(
        map_bin_cm=5, map_sigma_cm=0, speed_sigma_s=0, min_run_s=0
    )
    fitted = ThetaSequenceDecoder(t, x, spikes, config=config)

    # Spikes land at centers of bins crossed between video samples, including
    # the last interpolated segment where the right endpoint extends the grid.
    peaks = fitted.place_field_peaks(0.06)
    np.testing.assert_array_equal(peaks[[0, 2, 3], 0], [7.5, 17.5, 27.5])
    assert peaks.shape == (4, 1)

    stricter = ThetaSequenceDecoder(
        t, x, spikes, config=replace(config, map_min_occupancy_s=0.021)
    )
    assert np.isnan(stricter.place_field_peaks(0.06)).all()


def test_spike_at_inferred_direction_change_trains_only_the_new_map() -> None:
    t = np.arange(6) * 0.04
    x = [0, 10, 20, 15, 0, -10]
    config = ThetaSequenceConfig(
        map_bin_cm=5, map_sigma_cm=0, speed_sigma_s=0, map_min_occupancy_s=0
    )
    fitted = ThetaSequenceDecoder(t, x, [[t[3]]], config=config)

    # The positive-direction unit is silent, so its peak ties at the first bin.
    assert fitted.place_field_peaks(t[1])[0, 0] == 2.5
    assert fitted.place_field_peaks(t[3])[0, 0] == 12.5


def test_external_linear_routes_choose_independent_maps_and_boundaries() -> None:
    t = np.arange(0, 8, 0.01)
    x = 30 * (t % 2)
    routes = np.select(
        [t < 2, t < 4, t < 6],
        ["outbound", "inbound", "left branch"],
        default=None,
    )
    spikes = [
        t[np.r_[np.arange(18, 24), np.arange(280, 286), np.arange(537, 543)]],
        t[np.r_[np.arange(24, 30), np.arange(286, 292), np.arange(543, 549)]],
    ]
    config = ThetaSequenceConfig(speed_sigma_s=0, map_sigma_cm=0, min_active_units=2)
    fitted = ThetaSequenceDecoder(t, x, spikes, linear_route=routes, config=config)
    peaks = [fitted.place_field_peaks(reference)[0, 0] for reference in (1, 3, 5)]
    assert peaks[0] < peaks[1] < peaks[2]
    assert np.isnan(fitted.place_field_peaks(7)).all()
    decoded = fitted.decode_windows([1, 1.99, 3, 5, 7], [1.02, 2.01, 3.02, 5.02, 7.02])
    np.testing.assert_array_equal(decoded.supported, [True, False, True, True, False])
    np.testing.assert_array_equal(decoded.travel_direction[decoded.supported, 0], 1)

    result = analyze_theta_sequences(
        t,
        x,
        spikes,
        cycles=[[0.15, 0.3], [1.95, 2.1], [2.78, 2.93], [5.35, 5.5], [7, 7.12]],
        linear_route=routes,
        config=config,
    )
    assert list(result.cycles.loc[[0, 2, 3], "linear_route"]) == [
        "outbound",
        "inbound",
        "left branch",
    ]
    assert not result.cycles.loc[[1, 4], "eligible"].any()
    assert result.cycles.loc[[1, 4], "linear_route"].isna().all()
    positions = result.bins.groupby("cycle_id").position_x_cm.mean()
    assert positions.loc[0] < positions.loc[2] < positions.loc[3]


def test_external_linear_route_respects_lap_boundaries_with_same_label() -> None:
    t = np.arange(0, 4, 0.01)
    fitted = ThetaSequenceDecoder(
        t,
        30 * t,
        [t[::5]],
        linear_route=np.ones(len(t), dtype=int),
        epochs=[[0, 2], [2, 4]],
    )
    decoded = fitted.decode_windows([1, 1.99, 3], [1.02, 2.01, 3.02])
    np.testing.assert_array_equal(decoded.supported, [True, False, True])
    np.testing.assert_array_equal(
        fitted.place_field_peaks(1), fitted.place_field_peaks(3)
    )


def test_linear_route_requires_aligned_1d_labels() -> None:
    t = np.arange(0, 2, 0.01)
    with pytest.raises(ValueError, match="one label per 1D position"):
        ThetaSequenceDecoder(t, t, [t[::2]], linear_route=["outbound"])
    with pytest.raises(ValueError, match="one label per 1D position"):
        analyze_theta_sequences(
            t, np.column_stack((t, t)), [t[::2]], linear_route=np.ones(len(t))
        )


def test_lfp_and_independent_population_anchors(linear_session: tuple) -> None:
    t, x, spikes, _, config = linear_session
    lfp_t = np.arange(0, 10, 0.002)
    lfp = np.cos(2 * np.pi * 8 * lfp_t)
    lfp[(lfp_t > 4) & (lfp_t < 5)] = np.nan
    result = analyze_theta_sequences(
        t,
        x,
        spikes,
        lfp=(lfp_t, lfp),
        config=replace(config, n_shuffles=0),
    )
    assert result.cycle_source == "lfp"
    assert result.cycles.duration.median() == pytest.approx(0.125, abs=0.002)
    assert not ((result.cycles.start < 5) & (result.cycles.stop > 4)).any()
    anchors = [np.arange(0, 20, 0.125) + shift for shift in np.linspace(0, 0.02, 20)]
    partial = nel.SpikeTrainArray(
        timestamps=anchors, support=nel.EpochArray([[0, 3], [6, 9]]), fs=20000
    )
    restricted = analyze_theta_sequences(t, x, spikes, anchor_spike_times=partial)
    assert len(restricted.cycles) > 10
    assert (restricted.cycles.stop.le(3) | restricted.cycles.start.ge(6)).all()
    assert restricted.cycles.stop.max() <= 9
    triggers = ThetaSequenceDecoder(t, x, spikes).population_triggers(
        [[1, 1.12], [3.2, 3.32]], spike_times=partial
    )
    assert triggers.n_calibration_cycles == 1
    proxy = analyze_theta_sequences(
        t, x, spikes, anchor_spike_times=anchors, config=config
    )
    assert proxy.cycle_source == "spikes" and len(proxy.cycles) > 90
    assert (proxy.cycles.start < proxy.cycles.trigger).all()
    assert (proxy.cycles.trigger < proxy.cycles.stop).all()
    assert proxy.cycles.duration.median() == pytest.approx(0.125, abs=0.005)
    interior = proxy.cycles.query("start > 2 and stop < 8")
    assert len(interior) > 5
    np.testing.assert_allclose(interior.trigger % 0.125, 0.01, atol=0.008)
    np.testing.assert_allclose(interior.start % 0.125, 0.0725, atol=0.008)
    centered = analyze_theta_sequences(
        t,
        x,
        spikes,
        anchor_spike_times=anchors,
        population_window_s=0.1,
        config=replace(config, n_shuffles=0, align_to_trigger=True),
    )
    assert centered.cycle_source == "spikes" and len(centered.cycles) > 90
    np.testing.assert_allclose(centered.cycles.duration, 0.1)
    np.testing.assert_allclose(centered.cycles.trigger, centered.cycles.center)
    assert (
        centered.cycles.start.to_numpy()[1:] >= centered.cycles.stop.to_numpy()[:-1]
    ).all()
    wide = analyze_theta_sequences(
        t,
        x,
        spikes,
        anchor_spike_times=anchors,
        population_window_s=0.14,
        config=replace(config, n_shuffles=0),
    )
    assert 0 < len(wide.cycles) < len(centered.cycles)
    np.testing.assert_allclose(wide.cycles.duration, 0.14)
    assert (wide.cycles.start.to_numpy()[1:] >= wide.cycles.stop.to_numpy()[:-1]).all()
    with pytest.raises(ValueError, match="spike-derived"):
        analyze_theta_sequences(
            t, x, spikes, cycles=[[1.9, 2.0]], population_window_s=0.1
        )
    with pytest.raises(ValueError, match="independent"):
        analyze_theta_sequences(t, x, spikes, config=config)
