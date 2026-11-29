import numpy as np
import pytest
from scipy.signal import firwin

from neuro_py.lfp.spectral import filter_signal


@pytest.fixture
def sample_signal():
    """Generate a sample signal with multiple frequency components."""
    fs = 1000  # Sampling rate (Hz)
    t = np.linspace(0, 1, fs, endpoint=False)  # Time vector (1 second)
    # Create a signal with 1 Hz and 50 Hz components
    sig = np.sin(2 * np.pi * 1 * t) + 0.5 * np.sin(2 * np.pi * 50 * t)
    return sig, fs


def test_filter_signal_fir_lowpass(sample_signal):
    """Test FIR lowpass filter."""
    sig, fs = sample_signal
    pass_type = "lowpass"
    f_range = 10  # Lowpass filter at 10 Hz
    filt_sig = filter_signal(
        sig, fs, pass_type, f_range, filter_type="fir", remove_edges=False
    )

    # Assert that the output shape matches the input shape
    assert filt_sig.shape == sig.shape

    # Assert that high-frequency noise (50 Hz) is attenuated
    assert np.max(filt_sig) < np.max(sig)


def test_filter_signal_fir_highpass(sample_signal):
    """Test FIR highpass filter."""
    sig, fs = sample_signal
    pass_type = "highpass"
    f_range = 10  # Highpass filter at 10 Hz
    filt_sig = filter_signal(
        sig, fs, pass_type, f_range, filter_type="fir", remove_edges=False
    )

    # Assert that the output shape matches the input shape
    assert filt_sig.shape == sig.shape

    # Assert that low-frequency component (1 Hz) is attenuated
    assert np.mean(filt_sig[:100]) < np.mean(sig[:100])


def test_filter_signal_fir_with_nan_handling(sample_signal):
    """Test FIR filter with edge removal."""
    sig, fs = sample_signal
    pass_type = "lowpass"
    f_range = 10  # Lowpass filter at 10 Hz
    filt_sig = filter_signal(
        sig, fs, pass_type, f_range, filter_type="fir", remove_edges=True
    )

    # Assert that the output shape matches the input shape
    assert filt_sig.shape == sig.shape

    # Use np.nanmax to handle NaN values in assertions
    assert np.nanmax(filt_sig) < np.max(sig)

    # Assert that the first and last samples are NaN
    assert np.isnan(filt_sig[:10]).all()
    assert np.isnan(filt_sig[-10:]).all()


def test_fir_masks_time_edges_on_every_channel() -> None:
    sig = np.arange(24, dtype=float).reshape(2, 12)
    spec = dict(fs=100, pass_type="lowpass", f_range=10, n_seconds=0.05)

    masked = filter_signal(sig, **spec)
    unmasked = filter_signal(sig, **spec, remove_edges=False)

    assert np.isnan(masked[:, :2]).all()
    assert np.isnan(masked[:, -2:]).all()
    np.testing.assert_allclose(masked[:, 2:-2], unmasked[:, 2:-2])


@pytest.mark.parametrize("n_channels", [None, 2])
def test_fir_preserves_sample_count_when_kernel_is_longer_than_signal(
    n_channels: int | None,
) -> None:
    sig = np.array([0.0, 1.0, 0.0])
    expected = firwin(7, 0.2)[2:5]
    if n_channels is not None:
        sig = np.stack([sig, 2 * sig])
        expected = np.stack([expected, 2 * expected])

    filtered = filter_signal(
        sig, 100, "lowpass", 10, n_seconds=0.07, remove_edges=False
    )

    np.testing.assert_allclose(filtered, expected)


def test_one_tap_fir_has_no_edges_to_mask() -> None:
    sig = np.arange(12, dtype=float).reshape(2, 6)

    filtered = filter_signal(sig, 100, "lowpass", 10, n_seconds=0.01)

    np.testing.assert_array_equal(filtered, sig)


def test_filter_signal_invalid_pass_type(sample_signal):
    """Test invalid `pass_type` raises ValueError."""
    sig, fs = sample_signal
    with pytest.raises(ValueError, match="`pass_type` must be one of"):
        filter_signal(sig, fs, "invalid_type", (10, 20))


@pytest.mark.parametrize(
    ("pass_type", "f_range", "message"),
    [
        ("lowpass", (10, None), "high cutoff"),
        ("highpass", (None, 10), "low cutoff"),
    ],
)
def test_filter_signal_requires_the_correct_single_cutoff(
    sample_signal, pass_type, f_range, message
):
    sig, fs = sample_signal

    with pytest.raises(ValueError, match=message):
        filter_signal(sig, fs, pass_type, f_range)
