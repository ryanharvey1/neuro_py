import itertools
import os
import types
import unittest
import warnings
from fractions import Fraction

import numpy as np

from neuro_py.ensemble.pairwise_bias_correlation import (
    _shuffle_p_value,
    _shuffle_z_score,
    bias_tensor,
    cosine_similarity_matrices,
    skew_bias_matrix,
)
from neuro_py.ensemble.replay import HigherOrderBias, PairwiseBias

# Example sequence s = 12444433131124 from Roth (2016), Figure 2.1, with
# neurons relabeled 1..4 -> 0..3.
THESIS_SEQUENCE = np.array([int(c) - 1 for c in "12444433131124"])


def _thesis_tuple(label):
    return tuple(int(c) - 1 for c in label)


def _brute_force_counts(sequence, n_neurons, order):
    counts = np.zeros((n_neurons,) * order)
    for idx in itertools.combinations(range(len(sequence)), order):
        counts[tuple(sequence[list(idx)])] += 1
    return counts


def _simulate_sequences(
    rng, n_neurons, n_seqs, seq_duration=0.1, jitter=0.005, reverse=False, shuffle=False
):
    """Noisy copies of the sequence 0, 1, ..., n_neurons - 1, one per epoch."""
    template = np.arange(n_neurons)[::-1] if reverse else np.arange(n_neurons)
    starts = np.arange(n_seqs) * 2 * seq_duration
    spikes, neuron_ids = [], []
    for start in starts:
        times = np.linspace(start, start + seq_duration, n_neurons)
        times = np.clip(
            times + rng.uniform(-jitter, jitter, n_neurons), start, start + seq_duration
        )
        order = np.argsort(times, kind="stable")
        spikes.append(times[order])
        neuron_ids.append(template[order])
    spikes = np.concatenate(spikes)
    neuron_ids = np.concatenate(neuron_ids)
    if shuffle:
        neuron_ids = rng.permutation(neuron_ids)
    intervals = np.column_stack([starts, starts + seq_duration])
    return spikes, neuron_ids, intervals


class TestBiasTensor(unittest.TestCase):
    def test_counts_match_thesis_examples(self):
        t = np.arange(len(THESIS_SEQUENCE))

        # Example 2.15: pairwise bias-count matrix.
        expected_pairwise = np.array(
            [[6, 5, 4, 8], [3, 1, 3, 6], [8, 3, 3, 3], [12, 4, 12, 10]]
        )
        np.testing.assert_array_equal(
            bias_tensor(t, THESIS_SEQUENCE, 4, order=2, kind="count"),
            expected_pairwise,
        )

        # Example 2.26: order-3 bias-count vector.
        expected_order3 = {
            "123": 3, "124": 9, "132": 4, "134": 4, "142": 4, "143": 12,
            "213": 1, "214": 3, "231": 8, "234": 3, "241": 12, "243": 12,
            "312": 8, "314": 8, "321": 0, "324": 3, "341": 0, "342": 0,
            "412": 12, "413": 4, "421": 0, "423": 0, "431": 32, "432": 12,
        }  # fmt: skip
        counts = bias_tensor(t, THESIS_SEQUENCE, 4, order=3, kind="count")
        for label, expected in expected_order3.items():
            self.assertEqual(counts[_thesis_tuple(label)], expected, label)

    def test_probability_matches_thesis_example(self):
        t = np.arange(len(THESIS_SEQUENCE))
        prob = bias_tensor(t, THESIS_SEQUENCE, 4, order=3, kind="probability")
        expected = {
            "123": Fraction(1, 8),
            "124": Fraction(9, 40),
            "132": Fraction(1, 6),
            "213": Fraction(1, 24),
            "321": Fraction(0),
            "431": Fraction(8, 15),
            "432": Fraction(2, 5),
        }
        for label, value in expected.items():
            self.assertAlmostEqual(prob[_thesis_tuple(label)], float(value), msg=label)

    def test_counts_match_brute_force_with_ties(self):
        rng = np.random.default_rng(0)
        for _ in range(30):
            n_neurons = int(rng.integers(1, 6))
            n_spikes = int(rng.integers(0, 20))
            order = int(rng.integers(1, 5))
            neuron_ids = rng.integers(0, n_neurons, n_spikes)
            spike_times = rng.integers(0, 6, n_spikes).astype(float)  # many ties
            sequence = neuron_ids[np.lexsort((neuron_ids, spike_times))]
            np.testing.assert_array_equal(
                bias_tensor(spike_times, neuron_ids, n_neurons, order, kind="count"),
                _brute_force_counts(sequence, n_neurons, order),
            )

    def test_order_two_skew_equals_skew_bias_matrix(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            n_neurons = 6
            n_spikes = int(rng.integers(0, 40))
            # Neuron 5 never fires, so its row and column are filled.
            neuron_ids = rng.integers(0, n_neurons - 1, n_spikes)
            spike_times = np.sort(rng.integers(0, 15, n_spikes).astype(float))
            order = np.lexsort((neuron_ids, spike_times))
            np.testing.assert_allclose(
                bias_tensor(spike_times, neuron_ids, n_neurons, order=2),
                skew_bias_matrix(
                    spike_times[order], neuron_ids[order], n_neurons, np.nan
                ),
                equal_nan=True,
            )

    def test_biases_over_orderings_of_each_neuron_set(self):
        rng = np.random.default_rng(2)
        neuron_ids = rng.integers(0, 5, 60)
        spike_times = rng.uniform(0, 1, 60)
        order = 3
        prob = bias_tensor(spike_times, neuron_ids, 5, order, kind="probability")
        skew = bias_tensor(spike_times, neuron_ids, 5, order, kind="skew")
        for neuron_set in itertools.combinations(np.unique(neuron_ids), order):
            orderings = list(itertools.permutations(neuron_set))
            self.assertAlmostEqual(sum(prob[v] for v in orderings), 1.0)
            self.assertAlmostEqual(sum(skew[v] for v in orderings), 0.0)
        self.assertTrue(np.all(skew[~np.isnan(skew)] >= -1))
        self.assertTrue(np.all(skew[~np.isnan(skew)] <= 5))

    def test_order_three_distinguishes_sequences_with_equal_pairwise_biases(self):
        # Examples 2.21 and 2.23: s1 = 123321 and s2 = 321123.
        s1 = np.array([0, 1, 2, 2, 1, 0])
        s2 = np.array([2, 1, 0, 0, 1, 2])
        t = np.arange(6)
        np.testing.assert_array_equal(
            bias_tensor(t, s1, 3, order=2, kind="count"),
            bias_tensor(t, s2, 3, order=2, kind="count"),
        )
        self.assertEqual(bias_tensor(t, s1, 3, kind="count")[1, 2, 0], 2)
        self.assertEqual(bias_tensor(t, s2, 3, kind="count")[1, 2, 0], 0)

    def test_unsorted_spikes_are_ordered_by_time(self):
        rng = np.random.default_rng(3)
        spike_times = rng.uniform(0, 1, 30)
        neuron_ids = rng.integers(0, 4, 30)
        order = np.argsort(spike_times)
        np.testing.assert_array_equal(
            bias_tensor(spike_times, neuron_ids, 4),
            bias_tensor(spike_times[order], neuron_ids[order], 4),
        )

    def test_shape_and_fill_values(self):
        spike_times = np.arange(6, dtype=float)
        neuron_ids = np.array([0, 1, 2, 0, 1, 2])  # neuron 3 is silent
        tensor = bias_tensor(spike_times, neuron_ids, 4, order=3, fillneutral=-9.0)
        self.assertEqual(tensor.shape, (4, 4, 4))
        self.assertEqual(tensor[0, 0, 1], -9.0)  # repeated neuron
        self.assertEqual(tensor[0, 1, 3], -9.0)  # silent neuron
        self.assertNotEqual(tensor[0, 1, 2], -9.0)
        self.assertEqual(
            bias_tensor(spike_times[:0], neuron_ids[:0], 0).shape, (0,) * 3
        )

    def test_invalid_inputs_raise(self):
        t = np.arange(3, dtype=float)
        ids = np.array([0, 1, 2])
        with self.assertRaises(ValueError):
            bias_tensor(t, ids, 3, order=0)
        with self.assertRaises(ValueError):
            bias_tensor(t, ids, 3, kind="skew-symmetric")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bias_tensor(t, ids, 2)  # id 2 out of range
        with self.assertRaises(ValueError):
            bias_tensor(t[:2], ids, 3)
        with self.assertRaisesRegex(ValueError, "integers"):
            # Would otherwise truncate to [0, 0, 2].
            bias_tensor(t, np.array([-0.9, 0.5, 2.0]), 3, order=1, kind="count")
        with self.assertRaisesRegex(ValueError, "non-negative"):
            bias_tensor(t, np.array([-1, 0, 1]), 3)
        with self.assertRaisesRegex(ValueError, "finite"):
            bias_tensor(np.array([0.0, np.nan, 2.0]), ids, 3)
        with self.assertRaisesRegex(ValueError, "1D"):
            bias_tensor(t.reshape(1, 3), ids.reshape(1, 3), 3)
        # Whole-number float ids are accepted.
        np.testing.assert_array_equal(
            bias_tensor(t, ids.astype(float), 3), bias_tensor(t, ids, 3)
        )

    def test_integer_timestamps_keep_their_order(self):
        # Distinct ticks above 2**53 collapse in float64, which would turn the
        # order 1 -> 0 into a tie broken as 0 -> 1.
        ticks = np.array([10**18, 10**18 + 1], dtype=np.int64)
        counts = bias_tensor(ticks, np.array([1, 0]), 2, order=2, kind="count")
        np.testing.assert_array_equal(counts, [[0, 0], [1, 0]])


class TestHigherOrderBias(unittest.TestCase):
    n_neurons = 8

    def _fit_transform_pair(self, task_intervals, allow_reverse_replay):
        rng = np.random.default_rng(4)
        task_spikes, task_neurons, task_epochs = _simulate_sequences(
            rng, self.n_neurons, 6, jitter=0.01
        )
        post_spikes, post_neurons, post_epochs = _simulate_sequences(
            rng, self.n_neurons, 5, jitter=0.02, reverse=allow_reverse_replay
        )
        # Drop some post spikes so intervals have different active neurons.
        keep = rng.uniform(size=post_spikes.size) > 0.3
        post_spikes, post_neurons = post_spikes[keep], post_neurons[keep]
        intervals = task_epochs if task_intervals else None

        results = []
        for model in (
            PairwiseBias(num_shuffles=40, random_state=0),
            HigherOrderBias(order=2, num_shuffles=40, random_state=0),
        ):
            model.fit_transform(
                task_spikes,
                task_neurons,
                intervals,
                post_spikes,
                post_neurons,
                post_epochs,
                allow_reverse_replay=allow_reverse_replay,
                parallel=False,
            )
            results.append(model)
        return results

    def test_order_two_reproduces_pairwise_bias(self):
        for task_intervals in (False, True):
            for allow_reverse_replay in (False, True):
                with self.subTest(
                    task_intervals=task_intervals,
                    allow_reverse_replay=allow_reverse_replay,
                ):
                    pairwise, higher = self._fit_transform_pair(
                        task_intervals, allow_reverse_replay
                    )
                    np.testing.assert_allclose(
                        higher.task_skew_bias, pairwise.task_skew_bias, equal_nan=True
                    )
                    for attr in (
                        "observed_correlation_",
                        "shuffled_correlations_",
                        "z_score_",
                        "p_value_",
                    ):
                        np.testing.assert_allclose(
                            getattr(higher, attr),
                            getattr(pairwise, attr),
                            rtol=1e-10,
                            atol=1e-12,
                            err_msg=attr,
                        )

    def test_order_three_detects_forward_replay(self):
        rng = np.random.default_rng(5)
        task = _simulate_sequences(rng, self.n_neurons, 6, jitter=0.01)
        post_sig = _simulate_sequences(rng, self.n_neurons, 5, jitter=0.02)
        post_nonsig = _simulate_sequences(
            rng, self.n_neurons, 5, jitter=0.02, shuffle=True
        )

        np.random.seed(0)
        model = HigherOrderBias(order=3, num_shuffles=100)
        z_sig, p_sig, corr_sig = model.fit_transform(*task, *post_sig, parallel=False)
        z_nonsig, p_nonsig, _ = model.transform(*post_nonsig, parallel=False)

        self.assertEqual(model.task_skew_bias.shape, (self.n_neurons,) * 3)
        self.assertEqual(p_sig.shape, (5,))
        self.assertEqual(model.shuffled_correlations_.shape, (5, 100))
        self.assertTrue(np.all(p_sig < 0.05))
        self.assertTrue(np.all(corr_sig > 0.5))
        self.assertLess(np.mean(p_sig), np.mean(p_nonsig))
        self.assertIsNone(model.observed_correlation_reverse_)

    def test_order_three_reverse_replay_uses_reversed_template(self):
        rng = np.random.default_rng(6)
        task = _simulate_sequences(rng, self.n_neurons, 6, jitter=0.0)
        post_reverse = _simulate_sequences(
            rng, self.n_neurons, 5, jitter=0.0, reverse=True
        )

        np.random.seed(0)
        model = HigherOrderBias(order=3, num_shuffles=100)
        _, p_forward_only, corr_forward = model.fit_transform(
            *task, *post_reverse, parallel=False
        )
        # A reversed pure sequence is only weakly anti-correlated at order 3
        # (cosine -1/5), unlike the sign flip of pairwise biases.
        np.testing.assert_allclose(corr_forward, -0.2)
        self.assertTrue(np.all(p_forward_only > 0.05))

        _, p_reverse, _ = model.transform(
            *post_reverse, allow_reverse_replay=True, parallel=False
        )
        np.testing.assert_allclose(model.observed_correlation_reverse_, 1.0)
        self.assertEqual(model.shuffled_correlations_reverse_.shape, (5, 100))
        self.assertEqual(model.z_score_reverse_.shape, (5,))
        self.assertTrue(np.all(p_reverse < 0.05))

    def test_active_neuron_correlation_matches_full_tensor(self):
        rng = np.random.default_rng(7)
        task_spikes, task_neurons, _ = _simulate_sequences(rng, self.n_neurons, 4)
        post_spikes = np.sort(rng.uniform(0, 1, 25))
        post_neurons = rng.integers(0, 5, 25)  # neurons 5-7 silent
        post_intervals = np.array([[0.0, 0.5], [0.5, 1.0], [2.0, 3.0]])

        # Rounding the task times to 20 ms creates simultaneous spikes.
        for ties, task_times in (
            (False, task_spikes),
            (True, np.round(task_spikes, 2)),
        ):
            for fillneutral in (np.nan, 0.0, 0.25):
                with self.subTest(ties=ties, fillneutral=fillneutral):
                    model = HigherOrderBias(
                        order=3, num_shuffles=2, fillneutral=fillneutral
                    ).fit(task_times, task_neurons)
                    self.assertEqual(model.task_skew_bias_reverse is not None, ties)
                    model.transform(
                        post_spikes,
                        post_neurons,
                        post_intervals,
                        allow_reverse_replay=True,
                        parallel=False,
                    )
                    task = model.task_skew_bias
                    # The reverse template is that of the time-reflected task.
                    reflected = bias_tensor(
                        -task_times,
                        task_neurons,
                        self.n_neurons,
                        order=3,
                        fillneutral=fillneutral,
                    )
                    for i, (start, end) in enumerate(post_intervals):
                        in_interval = (post_spikes >= start) & (post_spikes <= end)
                        post = bias_tensor(
                            post_spikes[in_interval],
                            post_neurons[in_interval],
                            self.n_neurons,
                            order=3,
                            fillneutral=fillneutral,
                        )
                        np.testing.assert_allclose(
                            model.observed_correlation_[i],
                            cosine_similarity_matrices(task, post),
                            equal_nan=True,
                        )
                        np.testing.assert_allclose(
                            model.observed_correlation_reverse_[i],
                            cosine_similarity_matrices(reflected, post),
                            equal_nan=True,
                        )

    def test_reverse_replay_of_simultaneous_spikes(self):
        # The post event is the exact time reflection of the task. Ties are
        # ordered by neuron id in both, so reversing the template's axes
        # would score it -0.2 at order 3.
        task = (np.array([0.0, 0.0, 1.0]), np.array([0, 1, 2]))
        post = (np.array([0.0, 1.0, 1.0]), np.array([2, 0, 1]), np.array([[0.0, 1.0]]))
        for order in (2, 3):
            with self.subTest(order=order):
                model = HigherOrderBias(order=order, num_shuffles=5).fit(*task)
                model.transform(*post, allow_reverse_replay=True, parallel=False)
                np.testing.assert_allclose(model.observed_correlation_reverse_, 1.0)
                self.assertLess(model.observed_correlation_[0], 0)
        no_ties = HigherOrderBias(order=3).fit(np.arange(3.0), np.arange(3))
        self.assertIsNone(no_ties.task_skew_bias_reverse)

    def test_task_intervals_average_ignores_nan(self):
        rng = np.random.default_rng(8)
        spikes, neurons, intervals = _simulate_sequences(rng, 5, 4)
        # Silence a different neuron in each interval.
        keep = np.ones(spikes.size, dtype=bool)
        for i, (start, end) in enumerate(intervals):
            keep &= ~((spikes >= start) & (spikes <= end) & (neurons == i))
        spikes, neurons = spikes[keep], neurons[keep]

        model = HigherOrderBias(order=3).fit(spikes, neurons, intervals)
        per_interval = [
            bias_tensor(
                spikes[(spikes >= start) & (spikes <= end)],
                neurons[(spikes >= start) & (spikes <= end)],
                5,
                order=3,
            )
            for start, end in intervals
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            expected = np.nanmean(per_interval, axis=0)
        np.testing.assert_allclose(model.task_skew_bias, expected, equal_nan=True)

    def test_shuffles_do_not_depend_on_parallel_execution(self):
        rng = np.random.default_rng(9)
        task = _simulate_sequences(rng, self.n_neurons, 4)
        post = _simulate_sequences(rng, self.n_neurons, 3)
        for model_class, kwargs in (
            (HigherOrderBias, {"order": 3}),
            (PairwiseBias, {}),
        ):
            with self.subTest(model=model_class.__name__):
                runs = []
                for parallel in (False, True, True):
                    model = model_class(
                        num_shuffles=20, n_jobs=2, random_state=0, **kwargs
                    ).fit(*task)
                    z, p, _ = model.transform(
                        *post, allow_reverse_replay=True, parallel=parallel
                    )
                    runs.append((model.shuffled_correlations_, z, p))
                for run in runs[1:]:
                    for value, expected in zip(run, runs[0]):
                        np.testing.assert_array_equal(value, expected)

    def test_global_seed_makes_default_shuffles_reproducible(self):
        rng = np.random.default_rng(10)
        task = _simulate_sequences(rng, self.n_neurons, 4)
        post = _simulate_sequences(rng, self.n_neurons, 3)
        model = HigherOrderBias(order=3, num_shuffles=20, n_jobs=2).fit(*task)
        shuffles = []
        for seed, parallel in ((1, True), (1, False), (2, False)):
            np.random.seed(seed)
            model.transform(*post, parallel=parallel)
            shuffles.append(model.shuffled_correlations_.copy())
        np.testing.assert_array_equal(shuffles[0], shuffles[1])
        self.assertFalse(np.array_equal(shuffles[1], shuffles[2]))

    def test_unscorable_intervals_get_nan_significance(self):
        spikes, neurons = np.arange(3.0), np.arange(3)
        # A perfect match, two active neurons (no triple), and no spikes.
        intervals = np.array([[0.0, 2.0], [0.0, 1.0], [4.0, 5.0]])
        model = HigherOrderBias(order=3, num_shuffles=50).fit(spikes, neurons)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            z, p, corr = model.transform(spikes, neurons, intervals, parallel=False)
        self.assertEqual(corr[0], 1.0)
        self.assertTrue(np.all(np.isnan(corr[1:])))
        self.assertTrue(np.all(np.isnan(p[1:])))
        self.assertTrue(np.all(np.isnan(z[1:])))
        self.assertTrue(np.all(np.isnan(model.shuffled_correlations_[1:])))

    def test_interval_without_shared_tuples_is_not_significant(self):
        # Neurons 3-5 fire only outside the task interval, so every template
        # entry involving them is NaN and the event below shares no tuple.
        task_spikes = np.array([0.0, 1.0, 2.0, 10.0, 11.0, 12.0])
        task_neurons = np.arange(6)
        model = HigherOrderBias(order=3, num_shuffles=50).fit(
            task_spikes, task_neurons, np.array([[0.0, 2.0]])
        )
        z, p, corr = model.transform(
            np.arange(3.0), np.array([3, 4, 5]), np.array([[0.0, 2.0]]), parallel=False
        )
        np.testing.assert_array_equal(corr, [0.0])
        np.testing.assert_array_equal(p, [1.0])
        self.assertTrue(np.isnan(z[0]))

    def test_interval_jobs_are_built_lazily(self):
        spikes, neurons = np.arange(3.0), np.arange(3)
        model = HigherOrderBias(order=3).fit(spikes, neurons)
        jobs = model._interval_jobs(
            spikes,
            neurons,
            model.task_skew_bias,
            np.array([[0.0, 2.0], [0.0, 1.0]]),
            allow_reverse_replay=True,
            seeds=np.random.SeedSequence(0).spawn(2),
        )
        self.assertIsInstance(jobs, types.GeneratorType)
        self.assertEqual(len(list(jobs)), 2)

    def test_tensor_size_is_checked_before_allocation(self):
        empty_times, empty_ids = np.zeros(0), np.zeros(0, dtype=int)
        with self.assertRaisesRegex(ValueError, "too many to index"):
            bias_tensor(empty_times, empty_ids, 10**7, order=3)
        if hasattr(os, "sysconf"):
            # Sparse ids: max id 10**5 means a 10**15-entry order-3 template.
            with self.assertRaisesRegex(MemoryError, "relabel"):
                HigherOrderBias(order=3).fit(np.array([0.0, 1.0]), np.array([0, 10**5]))

    def test_invalid_usage_raises(self):
        with self.assertRaises(ValueError):
            HigherOrderBias(order=1)
        model = HigherOrderBias(order=3)
        with self.assertRaises(RuntimeError):
            model.transform(np.array([0.1]), np.array([0]), np.array([[0.0, 1.0]]))
        with self.assertRaisesRegex(ValueError, "sorted"):
            model.fit(np.array([0.3, 0.1, 0.2]), np.array([0, 1, 2]))
        model.fit(np.array([0.1, 0.2, 0.3]), np.array([0, 1, 2]))
        with self.assertRaises(ValueError):
            model.transform(
                np.array([0.1, 0.2]), np.array([0, 5]), np.array([[0.0, 1.0]])
            )
        with self.assertRaisesRegex(ValueError, "sorted"):
            model.transform(
                np.array([0.2, 0.1]), np.array([0, 1]), np.array([[0.0, 1.0]])
            )
        with self.assertRaisesRegex(ValueError, "shape"):
            model.transform(
                np.array([0.1, 0.2]), np.array([0, 1]), np.array([0.0, 1.0])
            )
        with self.assertRaisesRegex(ValueError, "integers"):
            model.transform(
                np.array([0.1, 0.2]), np.array([0.5, 1.0]), np.array([[0.0, 1.0]])
            )


def _all_orderings(n_neurons):
    """One interval per ordering of n single-spike neurons."""
    orderings = list(itertools.permutations(range(n_neurons)))
    spikes = np.concatenate(
        [10.0 * i + np.arange(n_neurons) for i in range(len(orderings))]
    )
    neurons = np.concatenate(orderings)
    starts = 10.0 * np.arange(len(orderings))
    return spikes, neurons, np.column_stack([starts, starts + n_neurons - 1])


class TestShuffleSignificance(unittest.TestCase):
    def test_p_value_counts_ties_and_ignores_undefined_values(self):
        observed = np.array([0.5, 0.5, np.nan, 0.5, 0.5])
        shuffled = np.array(
            [
                [0.5, 0.1, 0.9, 0.2],
                [0.5 - 1e-17, 0.5 - 1e-6, 0.1, 0.1],  # rounding-level tie
                [0.1, 0.2, 0.3, 0.4],
                [np.nan, 0.9, 0.1, np.nan],
                [np.nan, np.nan, np.nan, np.nan],
            ]
        )
        np.testing.assert_allclose(
            _shuffle_p_value(observed, shuffled),
            [3 / 5, 2 / 5, np.nan, 2 / 3, np.nan],
        )

    def test_z_score_is_nan_without_spread(self):
        observed = np.array([1.0, 1.0, np.nan, 1.0])
        shuffled = np.array([[0.0, 2.0], [0.3, 0.3 + 1e-17], [0.0, 2.0], [0.0, np.nan]])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            z = _shuffle_z_score(observed, shuffled)
        np.testing.assert_allclose(z, [0.0, np.nan, np.nan, np.nan])

    def test_p_values_match_exact_null_for_small_ensembles(self):
        # With one spike per neuron, a shuffle is a uniformly random ordering,
        # so the exact p-value of an ordering is the fraction of the n!
        # orderings whose statistic is at least as large.
        num_shuffles = 400
        for n_neurons in (3, 4):
            spikes, neurons, intervals = _all_orderings(n_neurons)
            task = (np.arange(n_neurons, dtype=float), np.arange(n_neurons))
            for name, model in (
                ("pairwise", PairwiseBias(num_shuffles=num_shuffles)),
                ("order 2", HigherOrderBias(order=2, num_shuffles=num_shuffles)),
                ("order 3", HigherOrderBias(order=3, num_shuffles=num_shuffles)),
            ):
                for reverse in (False, True):
                    with self.subTest(n=n_neurons, model=name, reverse=reverse):
                        model.fit(*task)
                        np.random.seed(0)
                        _, p, corr = model.transform(
                            spikes,
                            neurons,
                            intervals,
                            allow_reverse_replay=reverse,
                            parallel=False,
                        )
                        stat = corr
                        if reverse and isinstance(model, HigherOrderBias):
                            stat = np.maximum(corr, model.observed_correlation_reverse_)
                        elif reverse:
                            stat = np.abs(corr)
                        tol = 1e-12
                        exact = np.mean(
                            stat[np.newaxis, :] >= stat[:, np.newaxis] - tol, axis=1
                        )
                        bound = (
                            5 * np.sqrt(exact * (1 - exact) / num_shuffles)
                            + 2 / num_shuffles
                        )
                        self.assertTrue(
                            np.all(np.abs(p - exact) <= bound),
                            f"max |p - exact| = {np.max(np.abs(p - exact)):.3f}",
                        )
                        if n_neurons == 3:
                            # No ordering of 3 neurons is rarer than 1/6.
                            self.assertTrue(np.all(p > 0.05))

    def test_order_two_matches_pairwise_bias_with_tied_statistics(self):
        # Shuffled cosines that tie the observed one differ between the two
        # implementations by a few ulps; both must count them as ties.
        task_spikes, task_neurons = np.arange(6.0), np.array([0, 0, 2, 2, 1, 1])
        post = (np.arange(3.0), np.array([0, 1, 2]), np.array([[0.0, 2.0]]))
        for reverse in (False, True):
            p_values = []
            for model in (
                PairwiseBias(num_shuffles=99),
                HigherOrderBias(order=2, num_shuffles=99),
            ):
                model.fit(task_spikes, task_neurons)
                np.random.seed(0)
                _, p, _ = model.transform(
                    *post, allow_reverse_replay=reverse, parallel=False
                )
                p_values.append(p)
            np.testing.assert_array_equal(
                p_values[0], p_values[1], err_msg=str(reverse)
            )

    def test_pairwise_bias_unscorable_intervals_get_nan_significance(self):
        spikes, neurons = np.arange(3.0), np.arange(3)
        intervals = np.array([[0.0, 2.0], [0.0, 0.0], [4.0, 5.0]])
        model = PairwiseBias(num_shuffles=50).fit(spikes, neurons)
        np.random.seed(0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            z, p, corr = model.transform(spikes, neurons, intervals, parallel=False)
        self.assertAlmostEqual(corr[0], 1.0)
        self.assertTrue(np.all(np.isnan(p[1:])))
        self.assertTrue(np.all(np.isnan(z[1:])))


if __name__ == "__main__":
    unittest.main()
