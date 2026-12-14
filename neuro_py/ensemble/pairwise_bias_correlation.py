import os
from typing import Any, List, Literal, Optional, Tuple

import nelpy as nel
import numba
import numpy as np
import sklearn
import sklearn.metrics
from joblib import Parallel, delayed
from numba import njit, typed
from numpy.typing import NDArray

from neuro_py.io import loading
from neuro_py.process import intervals
from neuro_py.session.locate_epochs import (
    compress_repeated_epochs,
)
from neuro_py.spikes import spike_tools


@njit
def skew_bias_matrix(
    spike_times: NDArray[Any],
    neuron_ids: NDArray[Any],
    total_neurons: int,
    fillneutral: float = 0,
) -> NDArray[Any]:
    r"""
    Compute the pairwise skew-bias matrix for a given sequence of spikes.

    Parameters
    ----------
    spike_times : numpy.ndarray
        Spike times for the sequence, assumed to be sorted.
    neuron_ids : numpy.ndarray
        Neuron identifiers corresponding to `spike_times`.
        Values should be integers between 0 and `total_neurons - 1`.
    total_neurons : int
        Total number of neurons being considered.
    fillneutral : float, optional
        Value to fill for neutral bias, by default 0

    Returns
    -------
    numpy.ndarray
        Skew-bias matrix of size `(total_neurons, total_neurons)` where
        each entry represents the normalized bias between neuron pairs.

    Notes
    -----
    The probability-bias \( B_{ij} \) for neurons \( i \) and \( j \) is
    computed as:
    \[
    B_{ij} = \frac{nspikes_{ij}}{nspikes_i \cdot nspikes_j}
    \]
    where \( nspikes_{ij} \) is the count of spikes from neuron \( i \)
    occurring before spikes from neuron \( j \). If there are no spikes for
    either neuron, the bias is set to 0.5 (neutral bias).

    The skew-bias matrix is computed as:
    \[
    S_{ij} = 2 \cdot B_{ij} - 1
    \]
    where \( B_{ij} \) is the probability-bias matrix.

    The skew-bias matrix is a skew-symmetric matrix as \( S_{ij} = -S_{ji} \).
    The values are normalized between -1 and 1. A value of 1 indicates that
    neuron \( i \) spikes before neuron \( j \) in all cases, while -1 indicates
    the opposite. A value of 0 indicates that the order of spikes is random.

    References
    ----------
    .. [1] Roth, Z. (2016). Analysis of neuronal sequences using pairwise
        biases. arXiv, 11-16. https://arxiv.org/abs/1603.02916
    """
    bias = np.empty((total_neurons, total_neurons))
    nrn_spk_rindices = np.empty(total_neurons + 1, dtype=np.int64)
    nrn_spk_rindices[0] = 0

    nrns_st = typed.List()
    for _ in range(total_neurons):
        nrns_st.append(typed.List.empty_list(np.float64))
    for i, nrn_id in enumerate(neuron_ids):
        nrns_st[nrn_id].append(spike_times[i])
    for nnrn in range(total_neurons):
        nrn_spk_rindices[nnrn + 1] = nrn_spk_rindices[nnrn] + len(nrns_st[nnrn])

    nrns_st_all = np.empty(nrn_spk_rindices[-1], dtype=np.float64)
    for nnrn in range(total_neurons):
        nrns_st_all[nrn_spk_rindices[nnrn] : nrn_spk_rindices[nnrn + 1]] = np.asarray(
            nrns_st[nnrn]
        )

    # Build bias matrix
    for i in range(total_neurons):
        spikes_i = nrns_st_all[nrn_spk_rindices[i] : nrn_spk_rindices[i + 1]]
        nspikes_i = len(spikes_i)

        for j in range(i + 1, total_neurons):
            nspikes_j = len(nrns_st[j])
            if (nspikes_i == 0) or (nspikes_j == 0):
                bias[i, j] = bias[j, i] = fillneutral
            else:
                spikes_j = nrns_st_all[nrn_spk_rindices[j] : nrn_spk_rindices[j + 1]]

                nspikes_ij = np.searchsorted(spikes_i, spikes_j, side="right").sum()
                bias[i, j] = 2 * (nspikes_ij / (nspikes_i * nspikes_j)) - 1
                bias[j, i] = -bias[i, j]

    # set diagonal to fillneutral
    for i in range(total_neurons):
        bias[i, i] = fillneutral

    return bias


def cosine_similarity_matrices(matrix1: NDArray[Any], matrix2: NDArray[Any]) -> float:
    """
    Compute the cosine similarity between two flattened matrices

    Parameters
    ----------
    matrix1 : numpy.ndarray
        A normalized bias matrix
    matrix2 : numpy.ndarray
        Another normalized bias matrix

    Returns
    -------
    float
        The cosine similarity between the two matrices.
    """
    # Flatten matrices
    x = matrix1.flatten().reshape(1, -1)
    y = matrix2.flatten().reshape(1, -1)

    if np.all(np.isnan(x)) or np.all(np.isnan(y)):
        return np.nan

    # handle nan values
    x = np.nan_to_num(x)
    y = np.nan_to_num(y)

    cossim = sklearn.metrics.pairwise.cosine_similarity(x, y)

    # Compute cosine similarity
    return cossim.item()


def _tie_tolerance(observed: NDArray[np.float64]) -> NDArray[np.float64]:
    # The same statistic computed along different floating-point paths can
    # differ by a few ulps. Values this close count as ties, as in
    # scipy.stats.permutation_test.
    return 100 * np.finfo(np.float64).eps * np.maximum(1.0, np.abs(observed))


def _shuffle_p_value(observed: NDArray[Any], shuffled: NDArray[Any]) -> NDArray[Any]:
    """
    One-sided permutation p-value of each observed statistic.

    ``p = (1 + n_ge) / (1 + n_finite)``, where ``n_finite`` counts the finite
    shuffled values and ``n_ge`` those at least as large as the observation.
    Ties count toward the tail; with few active neurons many shuffles
    reproduce the observed statistic exactly. NaN where the observation is
    not finite or no shuffled value is.

    Parameters
    ----------
    observed : numpy.ndarray
        Observed statistics, shape ``(n,)``.
    shuffled : numpy.ndarray
        Shuffled statistics, shape ``(n, n_shuffles)``.

    Returns
    -------
    numpy.ndarray
        p-values, shape ``(n,)``.
    """
    observed = np.asarray(observed, dtype=np.float64)
    shuffled = np.asarray(shuffled, dtype=np.float64).reshape(observed.size, -1)
    finite = np.isfinite(shuffled)
    n_finite = finite.sum(axis=1)
    threshold = observed - _tie_tolerance(observed)
    n_ge = (finite & (shuffled >= threshold[:, np.newaxis])).sum(axis=1)

    p_value = np.full(observed.shape, np.nan)
    valid = np.isfinite(observed) & (n_finite > 0)
    p_value[valid] = (1 + n_ge[valid]) / (1 + n_finite[valid])
    return p_value


def _shuffle_z_score(observed: NDArray[Any], shuffled: NDArray[Any]) -> NDArray[Any]:
    """
    Z-score of each observed statistic against its finite shuffled values.

    Uses the population standard deviation. NaN where the observation is
    not finite, fewer than two shuffled values are finite, or the shuffled
    values do not vary beyond rounding error.

    Parameters
    ----------
    observed : numpy.ndarray
        Observed statistics, shape ``(n,)``.
    shuffled : numpy.ndarray
        Shuffled statistics, shape ``(n, n_shuffles)``.

    Returns
    -------
    numpy.ndarray
        Z-scores, shape ``(n,)``.
    """
    observed = np.asarray(observed, dtype=np.float64)
    shuffled = np.asarray(shuffled, dtype=np.float64).reshape(observed.size, -1)
    finite = np.isfinite(shuffled)
    z_score = np.full(observed.shape, np.nan)

    rows = np.isfinite(observed) & (finite.sum(axis=1) >= 2)
    if not rows.any():
        return z_score
    values, mask = shuffled[rows], finite[rows]
    mean = np.mean(values, axis=1, where=mask)
    std = np.std(values, axis=1, where=mask)
    spread = std > _tie_tolerance(observed[rows])
    z_rows = np.full(mean.shape, np.nan)
    z_rows[spread] = (observed[rows][spread] - mean[spread]) / std[spread]
    z_score[rows] = z_rows
    return z_score


def _validate_spike_sequence(
    spike_times: Any, neuron_ids: Any, require_sorted: bool = False
) -> Tuple[NDArray[Any], NDArray[np.int64]]:
    """
    Check a spike sequence and return its times and integer neuron ids.

    Integer spike times are kept as integers (unsigned ones become int64),
    since float64 cannot tell apart ticks above 2**53. Raises ValueError for
    arrays that are not 1D or differ in length, non-numeric or non-finite
    times, ids that are negative or not whole numbers, and, with
    ``require_sorted``, times that are not in ascending order.
    """
    times = np.asarray(spike_times)
    ids = np.asarray(neuron_ids)
    if times.ndim != 1 or ids.shape != times.shape:
        raise ValueError(
            "spike_times and neuron_ids must be 1D arrays of the same length"
        )
    if times.size == 0:
        return times.astype(np.float64), ids.astype(np.int64)

    if times.dtype.kind == "u":
        times = times.astype(np.int64)
    elif times.dtype.kind not in "if":
        raise ValueError("spike_times must be numeric")
    if times.dtype.kind == "f" and not np.isfinite(times).all():
        raise ValueError("spike_times must be finite")
    if require_sorted and np.any(times[1:] < times[:-1]):
        raise ValueError("spike_times must be sorted in ascending order")

    if ids.dtype.kind in "iu":
        int_ids = ids.astype(np.int64)
    elif (
        ids.dtype.kind == "f"
        and np.isfinite(ids).all()
        and np.array_equal(ids, np.round(ids))
    ):
        int_ids = ids.astype(np.int64)
    else:
        raise ValueError("neuron_ids must be integers")
    if int_ids.min() < 0:
        raise ValueError("neuron_ids must be non-negative")
    return times, int_ids


def _validate_intervals(intervals: Any) -> NDArray[Any]:
    """Check that intervals have shape (n_intervals, 2) and return them."""
    intervals = np.asarray(intervals)
    if intervals.ndim != 2 or intervals.shape[1] != 2:
        raise ValueError("intervals must have shape (n_intervals, 2)")
    return intervals


def _physical_memory_bytes() -> Optional[int]:
    """Physical memory of this machine, or None where it cannot be read."""
    sysconf = getattr(os, "sysconf", None)
    if sysconf is None:
        return None
    try:
        return int(sysconf("SC_PAGE_SIZE")) * int(sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError):
        return None


def _check_bias_tensor_size(total_neurons: int, order: int, n_copies: int = 1) -> None:
    """
    Raise before allocating order-k tensors that cannot be indexed or would
    not fit in this machine's memory.

    ``n_copies`` is the number of tensor-sized arrays alive at once.
    """
    # The counting buffer holds every prefix table, sum_m N**m entries
    # (Python ints, so this cannot overflow).
    entries = sum(total_neurons**m for m in range(order + 1))
    if entries > np.iinfo(np.int64).max:
        raise ValueError(
            f"An order-{order} bias tensor over {total_neurons} neurons has "
            f"{total_neurons}**{order} entries, too many to index."
        )
    n_bytes = 8 * entries * n_copies
    available = _physical_memory_bytes()
    if available is not None and n_bytes > available:
        raise MemoryError(
            f"Order-{order} bias tensors over {total_neurons} neurons need about "
            f"{n_bytes / 2**30:.1f} GiB, more than this machine's "
            f"{available / 2**30:.1f} GiB of memory. Use a lower order or fewer "
            "neurons. If neuron ids are sparse, relabel them 0..n-1 first, for "
            "example with np.unique(ids, return_inverse=True)."
        )


@njit(cache=True)
def _subsequence_counts(
    neuron_ids: NDArray[np.int64], total_neurons: int, order: int
) -> NDArray[np.float64]:
    """
    Count every length-``order`` subsequence of a symbol sequence.

    Returns a flat, row-major array of size ``total_neurons**order`` whose
    entry for the tuple ``(v_1, ..., v_k)`` is the number of index tuples
    ``i_1 < ... < i_k`` with ``neuron_ids[i_m] == v_m``. Runs in
    ``O(len(neuron_ids) * total_neurons**(order - 1))`` time by extending the
    counts of every shorter prefix as each spike arrives.
    """
    n = total_neurons
    sizes = np.empty(order + 1, dtype=np.int64)
    offsets = np.empty(order + 1, dtype=np.int64)
    size = 1
    total = 0
    for m in range(order + 1):
        sizes[m] = size
        offsets[m] = total
        total += size
        size *= n

    # buf holds the prefix-count tables T_0, ..., T_order back to back, where
    # T_m has n**m entries and T_0 is the single empty subsequence.
    buf = np.zeros(total, dtype=np.float64)
    buf[0] = 1.0
    for x in neuron_ids:
        # Longest prefixes first so this spike extends each subsequence once.
        for m in range(order, 0, -1):
            prev = offsets[m - 1]
            cur = offsets[m] + x
            for p in range(sizes[m - 1]):
                buf[cur + p * n] += buf[prev + p]
    return buf[offsets[order] :]


@njit(cache=True)
def _normalize_subsequence_counts(
    counts: NDArray[np.float64],
    spike_counts: NDArray[np.float64],
    total_neurons: int,
    order: int,
    skew: bool,
    fillneutral: float,
) -> None:
    """
    Turn flat subsequence counts into probability or skew biases in place.

    Tuples with a repeated neuron, or with a neuron that never spikes, are
    set to ``fillneutral``.
    """
    n = total_neurons
    n_orderings = 1.0
    for m in range(2, order + 1):
        n_orderings *= m

    digits = np.empty(order, dtype=np.int64)
    for idx in range(counts.size):
        rem = idx
        for m in range(order - 1, -1, -1):
            digits[m] = rem % n
            rem //= n

        denom = 1.0
        valid = True
        for m in range(order):
            d = digits[m]
            if spike_counts[d] == 0:
                valid = False
                break
            for q in range(m):
                if digits[q] == d:
                    valid = False
                    break
            if not valid:
                break
            denom *= spike_counts[d]

        if valid:
            prob = counts[idx] / denom
            counts[idx] = n_orderings * prob - 1.0 if skew else prob
        else:
            counts[idx] = fillneutral


def bias_tensor(
    spike_times: NDArray[Any],
    neuron_ids: NDArray[Any],
    total_neurons: int,
    order: int = 3,
    kind: Literal["skew", "probability", "count"] = "skew",
    fillneutral: float = np.nan,
) -> NDArray[np.float64]:
    r"""
    Compute the order-k bias tensor of a spike sequence.

    Generalizes :func:`skew_bias_matrix` from pairs of neurons to ordered
    k-tuples of neurons, following the higher-order biases of [1]_ (Sec. 2.4).

    Parameters
    ----------
    spike_times : numpy.ndarray
        Spike times of the sequence, shape ``(n_spikes,)``, finite. Need not
        be sorted; spikes are ordered by time, and simultaneous spikes are
        ordered by neuron id (as in :func:`skew_bias_matrix`). Integer times
        are compared as integers.
    neuron_ids : numpy.ndarray
        Neuron identifier of each spike, shape ``(n_spikes,)``. Values must
        be whole numbers in ``[0, total_neurons)``.
    total_neurons : int
        Total number of neurons, N.
    order : int, optional
        Number of neurons per bias, k (k >= 1). Default is 3.
    kind : {"skew", "probability", "count"}, optional
        Which bias to return. Default is ``"skew"``.

        - ``"count"``: the order-k bias count :math:`c_v`, the number of
          (not necessarily contiguous) subsequences equal to ``v``. Defined for
          every tuple, including tuples with repeated neurons.
        - ``"probability"``: the order-k probability bias
          :math:`b_v = c_v / (c_{v_1} \cdots c_{v_k})`.
        - ``"skew"``: the order-k skew bias :math:`\beta_v = k!\, b_v - 1`.
    fillneutral : float, optional
        Value for tuples with a repeated neuron or a silent neuron when
        ``kind`` is ``"probability"`` or ``"skew"``. Default is ``np.nan``.

    Returns
    -------
    numpy.ndarray
        Tensor of shape ``(total_neurons,) * order`` indexed by the ordered
        tuple of neurons ``(v_1, ..., v_k)``.

    Notes
    -----
    For a tuple :math:`v = (v_1, \dots, v_k)` of distinct neurons, the
    probability bias :math:`b_v` is the fraction of k-tuples of spikes (one
    spike from each neuron in ``v``) that occur in the order ``v``. For each
    set of k neurons the :math:`k!` probabilities over its orderings sum to 1.

    The thesis defines no higher-order skew bias. The skew bias returned here,
    \[
    \beta_v = k!\, b_v - 1,
    \]
    measures the deviation from chance (:math:`b_v = 1/k!`) in units of
    chance. It is 0 when the neurons fire in random order, sums to 0 over the
    :math:`k!` orderings of each neuron set, and for ``order=2`` equals the
    pairwise skew bias :math:`2 b_{ij} - 1` of :func:`skew_bias_matrix`
    exactly. Values lie in :math:`[-1, k! - 1]`.

    For L spikes, sorting takes :math:`O(L \log L)` time, counting
    :math:`O(L N^{k-1})` and converting counts to biases :math:`O(N^k)`. The
    result takes :math:`O(N^k)` memory, so keep ``order`` small (3 or 4)
    unless N is small. Sizes that would not fit in memory raise
    ``MemoryError`` before anything is allocated.

    References
    ----------
    .. [1] Roth, Z. (2016). Analysis of neuronal sequences using pairwise
        biases. arXiv, 17-21. https://arxiv.org/abs/1603.02916

    Examples
    --------
    The sequences 123321 and 321123 have the same pairwise biases but
    different order-3 biases (Examples 2.21 and 2.23 of [1]_):

    >>> s1 = np.array([0, 1, 2, 2, 1, 0])
    >>> s2 = np.array([2, 1, 0, 0, 1, 2])
    >>> t = np.arange(6)
    >>> np.array_equal(
    ...     bias_tensor(t, s1, 3, order=2, kind="count"),
    ...     bias_tensor(t, s2, 3, order=2, kind="count"),
    ... )
    True
    >>> bias_tensor(t, s1, 3, kind="count")[1, 2, 0]
    2.0
    >>> bias_tensor(t, s2, 3, kind="count")[1, 2, 0]
    0.0
    """
    if isinstance(order, bool) or int(order) != order or order < 1:
        raise ValueError(f"order must be a positive integer, got {order!r}")
    if kind not in ("skew", "probability", "count"):
        raise ValueError(f"kind must be 'skew', 'probability' or 'count', got {kind!r}")
    order = int(order)
    total_neurons = int(total_neurons)

    spike_times, ids = _validate_spike_sequence(spike_times, neuron_ids)
    if ids.size and ids.max() >= total_neurons:
        raise ValueError("neuron_ids must lie in [0, total_neurons)")

    _check_bias_tensor_size(total_neurons, order)
    return _bias_tensor_unchecked(
        spike_times, ids, total_neurons, order, kind, fillneutral
    )


def _bias_tensor_unchecked(
    spike_times: NDArray[Any],
    neuron_ids: NDArray[np.int64],
    total_neurons: int,
    order: int,
    kind: str,
    fillneutral: float,
) -> NDArray[np.float64]:
    """:func:`bias_tensor` without input checks, for already validated input."""
    ids = neuron_ids[np.lexsort((neuron_ids, spike_times))]
    counts = _subsequence_counts(ids, total_neurons, order)
    if kind != "count":
        spike_counts = np.bincount(ids, minlength=total_neurons).astype(np.float64)
        _normalize_subsequence_counts(
            counts,
            spike_counts,
            total_neurons,
            order,
            kind == "skew",
            float(fillneutral),
        )
    return counts.reshape((total_neurons,) * order)


def observed_and_shuffled_correlation(
    post_spikes: NDArray[Any],
    post_neurons: NDArray[Any],
    total_neurons: int,
    task_normalized: NDArray[Any],
    post_intervals: NDArray[Any],
    interval_i: int,
    num_shuffles: int = 100,
) -> Tuple[float, List[float]]:
    """
    Calculate observed and shuffled correlations between task and post-task neural activity.

    This function computes the correlation between normalized task bias matrix and
    post-task bias matrix, as well as correlations with shuffled post-task data.

    Parameters
    ----------
    post_spikes : np.ndarray
        Array of post-task spike times.
    post_neurons : np.ndarray
        Array of neuron IDs corresponding to post_spikes.
    total_neurons : int
        Total number of neurons in the dataset.
    task_normalized : np.ndarray
        Normalized bias matrix from task period.
    post_intervals : np.ndarray
        Array of post-task intervals, shape (n_intervals, 2).
    interval_i : int
        Index of the current interval to analyze.
    num_shuffles : int, optional
        Number of times to shuffle post-task data for null distribution, by default 100.

    Returns
    -------
    Tuple[float, List[float]]
        A tuple containing:
        - observed_correlation: float
            Cosine similarity between task and post-task bias matrices.
        - shuffled_correlation: List[float]
            List of cosine similarities between task and shuffled post-task bias matrices.
    """
    # for i_interval in range(post_intervals.shape[0]):
    idx = (post_spikes > post_intervals[interval_i][0]) & (
        post_spikes < post_intervals[interval_i][1]
    )

    post_bias_matrix = skew_bias_matrix(
        post_spikes[idx], post_neurons[idx], total_neurons
    )

    # Compute cosine similarity between task and post-task bias matrices
    observed_correlation = cosine_similarity_matrices(task_normalized, post_bias_matrix)

    # Shuffle post-task spikes and compute bias matrix
    shuffled_correlation = [
        cosine_similarity_matrices(
            task_normalized,
            skew_bias_matrix(
                post_spikes[idx],
                np.random.permutation(post_neurons[idx]),
                total_neurons,
            ),
        )
        for _ in range(num_shuffles)
    ]

    return observed_correlation, shuffled_correlation


def shuffled_significance(
    task_spikes: NDArray[Any],
    task_neurons: NDArray[Any],
    post_spikes: NDArray[Any],
    post_neurons: NDArray[Any],
    total_neurons: int,
    post_intervals: NDArray[Any] = np.array([[-np.inf, np.inf]]),
    num_shuffles: int = 100,
    n_jobs: int = -1,
):
    """
    Computes the significance of the task-post correlation by comparing against shuffled distributions.

    Parameters
    ----------
    task_spikes : np.ndarray
        Spike timestamps during the task. Shape is (n_spikes_task,)
    task_neurons : np.ndarray
        Neuron identifiers corresponding to each of `task_spikes`. Shape is
        (n_spikes_task,)
    post_spikes : np.ndarray
        Spike timestamps during post-task (e.g., sleep). Shape is
        (n_spikes_post,)
    post_neurons : np.ndarray
        Neuron identifiers corresponding to `post_spikes`. Shape is
        (n_spikes_post,)
    total_neurons : int
        Total number of neurons being considered
    post_intervals : np.ndarray, optional
        Intervals for post-task epochs, with shape (n_intervals, 2).
        Each row defines the start and end of an interval. May correspond to
        specific sleep states. Default is `np.array([[-np.inf, np.inf]])`,
        representing the entire range of post-task epochs
    num_shuffles : int, optional
        Number of shuffles to compute the significance. Default is 100
    n_jobs : int, optional
        Number of parallel jobs to use for shuffling. Default is -1 (use all
        available cores).

    Returns
    -------
    z_score : np.ndarray
        Z-scores of the observed correlations compared to the shuffled distributions.
        Shape is (n_intervals,).
    p_value : np.ndarray
        P-values indicating the significance of the observed correlation.
        Shape is (n_intervals,).

    Notes
    -----
    The function uses parallel processing to compute observed and shuffled
    correlations for each post-task interval. The z-score is calculated as:

        z_score = (observed_correlation - mean(shuffled_correlations)) / std(shuffled_correlations)

    The p-value is ``(1 + n_ge) / (1 + n_shuffles)``, where ``n_ge`` counts the
    shuffled correlations at least as large as the observed one (ties
    included). Intervals whose correlation is undefined get NaN.

    Examples
    --------
    >>> task_spikes = np.array([1.2, 3.4, 5.6])
    >>> task_neurons = np.array([0, 1, 0])
    >>> post_spikes = np.array([2.3, 4.5, 6.7])
    >>> post_neurons = np.array([1, 0, 1])
    >>> total_neurons = 2
    >>> post_intervals = np.array([[0, 10]])
    >>> z_score, p_value = shuffled_significance(task_spikes, task_neurons, post_spikes, post_neurons, total_neurons, post_intervals)
    >>> z_score
    array([1.23])
    >>> p_value
    array([0.04])
    """
    # set random seed for reproducibility
    np.random.seed(0)

    # Compute bias matrices for task epochs
    task_bias_matrix = skew_bias_matrix(task_spikes, task_neurons, total_neurons)

    # Get shuffled and observed correlations using parallel processing
    observed_correlation, shuffled_correlations = zip(
        *Parallel(n_jobs=n_jobs)(
            delayed(observed_and_shuffled_correlation)(
                post_spikes,
                post_neurons,
                total_neurons,
                task_bias_matrix,
                post_intervals,
                interval_i,
                num_shuffles,
            )
            for interval_i in range(post_intervals.shape[0])
        )
    )
    observed_correlation, shuffled_correlations = (
        np.array(observed_correlation),
        np.array(shuffled_correlations),
    )
    z_score = _shuffle_z_score(observed_correlation, shuffled_correlations)
    p_value = _shuffle_p_value(observed_correlation, shuffled_correlations)

    return z_score, p_value


if __name__ == "__main__":
    basepath = r"/run/user/1000/gvfs/smb-share:server=ayadatab.local,share=ayadatab1/data/HMC/HMC1/day8"
    epoch_df = loading.load_epoch(basepath)
    if epoch_df is None:
        raise FileNotFoundError(f"Could not load epoch metadata from {basepath}")
    # get session bounds to provide support
    session_bounds = nel.EpochArray(
        [epoch_df.startTime.iloc[0], epoch_df.stopTime.iloc[-1]]
    )
    # compress repeated sleep sessions
    epoch_df = compress_repeated_epochs(epoch_df)
    beh_epochs = nel.EpochArray(epoch_df[["startTime", "stopTime"]].values)

    st, cell_metrics = loading.load_spikes(
        basepath, putativeCellType="Pyr", brainRegion="CA1"
    )
    if st is None:
        raise FileNotFoundError(f"Could not load spikes from {basepath}")
    swr = loading.load_ripples_events(basepath, return_epoch_array=True)

    sleep_states = loading.load_SleepState_states(basepath)
    if sleep_states is None:
        raise FileNotFoundError(f"Could not load sleep-state metadata from {basepath}")
    theta = nel.EpochArray(sleep_states["THETA"])

    spike_spindices = spike_tools.get_spindices(st.data)

    task_idx = intervals.in_intervals(
        spike_spindices.spike_times, (beh_epochs[1] & theta).data
    )

    post_idx = intervals.in_intervals(spike_spindices.spike_times, beh_epochs[2].data)

    z_score, p_value = shuffled_significance(
        spike_spindices[task_idx]["spike_times"].values,
        spike_spindices[task_idx]["spike_id"].values,
        spike_spindices[post_idx]["spike_times"].values,
        spike_spindices[post_idx]["spike_id"].values,
        st.n_active,
        post_intervals=(beh_epochs[2] & swr)[:10].data,
    )
    print(z_score, p_value)
