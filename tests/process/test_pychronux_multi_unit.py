import nelpy as nel
import numpy as np
import pandas as pd
import pytest

from neuro_py.process import pychronux as px


FS = 128
BAND = [2, 20]
BOUNDS = np.array([[10, 14], [18, 22]])


def _native(ids: list[int], offsets: list[float]) -> nel.SpikeTrainArray:
    return nel.SpikeTrainArray(
        timestamps=[np.arange(10 + offset, 22, 0.125) for offset in offsets],
        unit_ids=ids,
        support=nel.EpochArray(BOUNDS),
    )


def test_multi_unit_fft_and_spectrogram_retain_per_unit_signals() -> None:
    units = _native([12, 7], [0.03, 0.07])
    contiguous = units[nel.EpochArray([[10, 14]])]
    t = 10 + np.arange(FS * 4) / FS
    f, mask = px.getfgrid(FS, len(t), BAND)
    bank = px.dpsschk((2.5, 4), len(t), FS)
    transforms, means, counts = px.mtfftpt(contiguous, bank, len(t), t, f, mask)
    assert transforms.shape == (len(f), 4, 2)
    for i in range(2):
        expected, mean, count = px.mtfftpt(
            contiguous.iloc[:, i], bank, len(t), t, f, mask
        )
        np.testing.assert_allclose(transforms[:, :, i], expected)
        np.testing.assert_array_equal(np.asarray(means)[i], mean)
        np.testing.assert_array_equal(np.asarray(counts)[i], count)

    gram = px.mtspecgrampt(units, FS, BAND, movingwin=(2, 1))
    assert gram.columns.names == ["unit", "time_s"]
    assert gram.columns.get_level_values(0).unique().tolist() == [12, 7]
    assert gram[12].columns.tolist() == [11, 12, 13, 19, 20, 21]
    power, frequencies = px.point_spectra(units, FS, BAND)
    standard = px.mtspectrumpt(units, FS, BAND, NW=3, n_tapers=5)
    np.testing.assert_allclose(power, standard)
    np.testing.assert_array_equal(frequencies, standard.index)
    lag, exposure = px.point_lag_spectrum(units, FS, BAND)
    for i, uid in enumerate([12, 7]):
        single = units.iloc[:, i]
        single_gram = px.mtspecgrampt(single, FS, BAND, movingwin=(2, 1))
        pd.testing.assert_frame_equal(gram[uid], single_gram)
        single_lag, single_exposure = px.point_lag_spectrum(single, FS, BAND)
        np.testing.assert_allclose(lag.iloc[:, i], single_lag.iloc[:, 0])
        pd.testing.assert_frame_equal(exposure, single_exposure)


@pytest.mark.parametrize("segmented", [False, True])
def test_pooled_cross_group_pairs_match_individual_calls(segmented: bool) -> None:
    a = _native([8, 2], [0.02, 0.05])
    b = _native([11, 5, 41], [0.01, 0.03, 0.09])
    kwargs = dict(time_support=BOUNDS if segmented else [10, 14], window_duration=2)
    csd = px.mtcsdpt(a, b, FS, BAND, return_complex=True, **kwargs)
    coherence = px.mtcoherencept(a, b, FS, BAND, **kwargs)
    pairs = [(u, v) for u in [8, 2] for v in [11, 5, 41]]
    assert list(csd.columns) == list(coherence.columns) == pairs
    assert csd.columns.names == ["unit1", "unit2"]
    for u, v in pairs:
        first, second = a.loc[:, u], b.loc[:, v]
        cross = px.mtcsdpt(first, second, FS, BAND, return_complex=True, **kwargs)
        coh = px.mtcoherencept(first, second, FS, BAND, **kwargs)
        np.testing.assert_allclose(csd[u, v], cross.CSD)
        np.testing.assert_allclose(coherence[u, v], coh.Coherence)

    selected = [(2, 41), (8, 5)]
    subset = px.mtcoherencept(a, b, FS, BAND, pairs=selected, **kwargs)
    pd.testing.assert_frame_equal(subset, coherence.loc[:, selected])
    with pytest.raises(ValueError, match="unit IDs"):
        px.mtcoherencept(a, b, FS, BAND, pairs=[(8, 99)], **kwargs)


def test_cross_group_coherograms_reuse_transforms_and_bound_selected_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    a = _native([8, 2], [0.02, 0.05])
    b = _native([11, 5, 41], [0.01, 0.03, 0.09])
    fft = px._point_fft
    calls = 0

    def count_fft(*args, **kwargs):
        nonlocal calls
        calls += 1
        return fft(*args, **kwargs)

    monkeypatch.setattr(px, "_point_fft", count_fft)
    gram, phase = px.mtcohgrampt(a, b, FS, BAND, movingwin=(2, 1))
    time = [11, 12, 13, 19, 20, 21]
    assert calls == len(time) * (2 + 3)
    assert gram.columns.names == phase.columns.names == ["unit1", "unit2", "time_s"]
    assert gram.attrs["unit_ids1"] == [8, 2]
    assert gram.attrs["unit_ids2"] == [11, 5, 41]
    assert gram.attrs["spike_counts2"] == [[16, 16, 16]] * len(time)
    expected, angles = px.mtcohgrampt(
        a.loc[:, 2], b.loc[:, 41], FS, BAND, movingwin=(2, 1)
    )
    match = gram.xs((2, 41), level=["unit1", "unit2"], axis=1)
    match_phase = phase.xs((2, 41), level=["unit1", "unit2"], axis=1)
    assert match.columns.tolist() == time
    np.testing.assert_allclose(match, expected)
    np.testing.assert_allclose(np.exp(1j * match_phase), np.exp(1j * angles))

    calls = 0
    subset, subset_phase = px.mtcohgrampt(
        a, b, FS, BAND, movingwin=(2, 1), pairs=[(2, 41)]
    )
    assert calls == len(time) * 2
    assert list(subset.columns) == [(2, 41, center) for center in time]
    np.testing.assert_allclose(subset, expected)
    np.testing.assert_allclose(np.exp(1j * subset_phase), np.exp(1j * angles))


def test_raw_group_keeps_silent_units_in_batch_results() -> None:
    spike_times = np.arange(0.04, 4, 0.125)
    a = np.empty(2, dtype=object)
    a[:] = [spike_times, np.array([])]
    b = [spike_times + 0.02]
    options = dict(time_support=[0, 4], movingwin=(2, 1))
    gram, phase = px.mtcohgrampt(a, b, FS, BAND, **options)
    assert gram.columns.get_level_values("unit1").unique().tolist() == [0, 1]
    assert gram[1, 0].isna().all().all() and phase[1, 0].isna().all().all()
    power = px.mtspecgrampt(a, FS, BAND, **options)
    assert (power[1] == 0).all().all()
    empty, _ = px.mtcohgrampt(a, b, FS, BAND, time_support=[0, 1], movingwin=(2, 1))
    assert empty.shape == (len(gram.index), 0)
    assert empty.columns.names == gram.columns.names


def test_hybrid_multi_unit_matches_single_calls_on_native_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    units = _native([33, 4], [0.02, 0.08])
    t = 10 + np.arange(12 * FS) / FS
    lfp = nel.AnalogSignalArray(np.cos(2 * np.pi * 8 * t), fs=FS, abscissa_vals=t)
    fft = px.mtfftc
    calls = 0

    def count_fft(*args, **kwargs):
        nonlocal calls
        calls += 1
        return fft(*args, **kwargs)

    monkeypatch.setattr(px, "mtfftc", count_fft)
    group_gram = px.mtcohgramcpt(lfp, units, fpass=BAND, movingwin=(2, 1))
    assert calls == 6  # one LFP transform per full window, not one per unit
    group = px.mtcoherencecpt(
        lfp, units, fpass=BAND, return_spectra=True, window_duration=2
    )
    assert group.columns.names == ["unit", "metric"]
    assert group.attrs["n_spikes"] == [64, 64]
    for label in [33, 4]:
        singles = px.mtcoherencecpt(
            lfp, units.loc[:, label], fpass=BAND, return_spectra=True, window_duration=2
        )
        for metric in singles.columns:
            np.testing.assert_allclose(group[label, metric], singles[metric])
        one_gram = px.mtcohgramcpt(
            lfp, units.loc[:, label], fpass=BAND, movingwin=(2, 1)
        )
        np.testing.assert_allclose(group_gram[label], one_gram)
