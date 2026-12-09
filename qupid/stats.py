from __future__ import annotations

import inspect
from collections import Counter
from typing import Callable, NamedTuple
from warnings import warn

import numpy as np
from joblib import Parallel, delayed
import pandas as pd
import scipy.stats as ss
from skbio import DistanceMatrix
from skbio.stats.distance import permanova as _skbio_permanova

from qupid.casematch import CaseMatchCollection, CaseMatchOneToMany, CaseMatchOneToOne
from qupid._exceptions import MissingSamplesInDistanceMatrixError

_SKBIO_PERMANOVA_HAS_SEED = "seed" in inspect.signature(_skbio_permanova).parameters


class _TestEntry(NamedTuple):
    fn: Callable
    method_name: str
    stat_name: str
    paired: bool


_TEST_REGISTRY: dict[str, _TestEntry] = {
    "t": _TestEntry(ss.ttest_ind, "t-test", "t", False),
    "ttest": _TestEntry(ss.ttest_ind, "t-test", "t", False),
    "t-test": _TestEntry(ss.ttest_ind, "t-test", "t", False),
    "mw": _TestEntry(ss.mannwhitneyu, "mann-whitney", "U", False),
    "mannwhitney": _TestEntry(ss.mannwhitneyu, "mann-whitney", "U", False),
    "mann-whitney": _TestEntry(ss.mannwhitneyu, "mann-whitney", "U", False),
    "paired-t": _TestEntry(ss.ttest_rel, "paired-t", "t", True),
    "ttest-rel": _TestEntry(ss.ttest_rel, "paired-t", "t", True),
    "paired-ttest": _TestEntry(ss.ttest_rel, "paired-t", "t", True),
    "wilcoxon": _TestEntry(ss.wilcoxon, "wilcoxon", "W", True),
    "wilcoxon-sr": _TestEntry(ss.wilcoxon, "wilcoxon", "W", True),
}


def bulk_permanova(
    casematches: CaseMatchCollection,
    distance_matrix: DistanceMatrix,
    permutations: int = 999,
    n_jobs: int = 1,
    parallel_args: dict | None = None,
    paired: bool = False,
    seed: int | None = None,
) -> pd.DataFrame:
    """Evaluate PERMANOVA on multiple case-control mappings.

    :param casematches: Mappings of cases to controls
    :type casematches: qupid.CaseMatchCollection

    :param distance_matrix: Distance matrix of cases and controls
    :type distance_matrix: skbio.DistanceMatrix

    :param permutations: Number of PERMANOVA permutations, defaults to 999
    :type permutations: int

    :param n_jobs: Number of jobs to run in parallel, defaults to 1
        (single CPU).  Pass ``-1`` to use all available cores.
    :type n_jobs: int

    :param parallel_args: Dictionary of arguments to be passed into
        joblib.Parallel. See the documentation for this class at
        https://joblib.readthedocs.io/en/latest/generated/joblib.Parallel.html
    :type parallel_args: dict

    :param paired: Whether to restrict permutations to swapping case and
        control labels within each matched pair, defaults to False. The
        pseudo-F statistic is unchanged; only the null distribution respects
        the matching (a restricted permutation test, Anderson & ter Braak
        2003), which is more powerful when matched pairs are similar.
        With ``permutations=0`` the p-value is NaN. When ``2**pairs`` is no
        more than ``permutations``, every swap is enumerated, the method
        name reads ``PERMANOVA (paired, exact)``, ``seed`` has no effect,
        and the smallest possible p-value is ``2 / 2**pairs``.
    :type paired: bool

    :param seed: Random seed for reproducible p-values. Each mapping gets
        its own child seed, so results do not depend on ``n_jobs``.
        Must be non-negative. Unpaired PERMANOVA with a seed requires
        scikit-bio 0.6.3 or later. By default does not provide a seed.
    :type seed: int

    :returns: PERMANOVA results for all mappings, including ``r_squared``,
        the fraction of total variation explained by case-control status
    :rtype: pd.DataFrame
    """
    if permutations < 0:
        raise ValueError(f"permutations must be non-negative, got {permutations}.")
    if seed is not None and seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}.")
    if seed is not None and not paired and not _SKBIO_PERMANOVA_HAS_SEED:
        raise ValueError(
            "Seeding unpaired PERMANOVA requires scikit-bio 0.6.3 or later. "
            "Upgrade scikit-bio, drop the seed, or use paired PERMANOVA."
        )
    if parallel_args is None:
        parallel_args = dict()

    if seed is None:
        seeds: list = [None] * len(casematches)
    else:
        seeds = np.random.SeedSequence(seed).spawn(len(casematches))

    pnova_results = Parallel(n_jobs=n_jobs, **parallel_args)(
        delayed(_single_permanova)(cm, distance_matrix, permutations, paired, s)
        for cm, s in zip(casematches, seeds)
    )
    pnova_results = pd.DataFrame.from_records(pnova_results)
    pnova_results.columns = [x.replace(" ", "_") for x in pnova_results.columns]
    explained = pnova_results["test_statistic"] * (
        pnova_results["number_of_groups"] - 1
    )
    residual = pnova_results["sample_size"] - pnova_results["number_of_groups"]
    # Zero within-group variation gives F = inf, so R² = 1, not inf/inf.
    pnova_results["r_squared"] = np.where(
        np.isinf(explained), 1.0, explained / (explained + residual)
    )
    pnova_results = pnova_results.sort_values(by="test_statistic", ascending=False)
    col_order = [
        "method_name",
        "test_statistic_name",
        "test_statistic",
        "r_squared",
        "p-value",
        "sample_size",
        "number_of_groups",
        "number_of_permutations",
    ]
    return pnova_results[col_order]


def bulk_univariate_test(
    casematches: CaseMatchCollection,
    values: pd.Series,
    test: str = "t",
    n_jobs: int = 1,
    parallel_args: dict | None = None,
) -> pd.DataFrame:
    """Evaluate univariate test on multiple case-control mappings.

    Supports both independent and paired tests. Paired tests (``paired-t``,
    ``wilcoxon``) align each case value with its matched control value by
    the pairing recorded in :class:`CaseMatchOneToOne`, which is more
    powerful than treating them as independent groups.

    :param casematches: Mappings of cases to controls
    :type casematches: qupid.CaseMatchCollection

    :param values: Numeric values to be used for statistical test
    :type values: pd.Series

    :param test: Statistical test to use:

        * ``'t'`` / ``'t-test'`` / ``'ttest'`` — independent t-test
        * ``'mw'`` / ``'mann-whitney'`` — Mann-Whitney U
        * ``'paired-t'`` / ``'ttest-rel'`` — paired t-test (uses matched pairing)
        * ``'wilcoxon'`` / ``'wilcoxon-sr'`` — Wilcoxon signed-rank (uses matched pairing)

        Defaults to ``'t'``.
    :type test: str

    :param n_jobs: Number of jobs to run in parallel, defaults to 1
        (single CPU)
    :type n_jobs: int

    :param parallel_args: Dictionary of arguments to be passed into
        joblib.Parallel. See the documentation for this class at
        https://joblib.readthedocs.io/en/latest/generated/joblib.Parallel.html
    :type parallel_args: dict

    :returns: Test results for all mappings
    :rtype: pd.DataFrame
    """
    test_lower = test.lower()
    if test_lower not in _TEST_REGISTRY:
        raise ValueError(f"test must be one of {sorted(_TEST_REGISTRY)}, got {test!r}")
    entry = _TEST_REGISTRY[test_lower]

    if parallel_args is None:
        parallel_args = dict()

    results = Parallel(n_jobs=n_jobs, **parallel_args)(
        delayed(_single_univariate_test)(cm, values, entry.fn, entry.paired)
        for cm in casematches
    )
    results = pd.DataFrame.from_records(results)
    results["method_name"] = entry.method_name
    results["test_statistic_name"] = entry.stat_name
    results["sample_size"] = [len(cm.cases) * 2 for cm in casematches]
    results["number_of_groups"] = 2
    results = results.sort_values(by="test_statistic", ascending=False)
    col_order = [
        "method_name",
        "test_statistic_name",
        "test_statistic",
        "p-value",
        "sample_size",
        "number_of_groups",
    ]
    return results[col_order]


def compute_covariate_balance(
    focus: pd.DataFrame,
    background: pd.DataFrame,
    casematch: CaseMatchOneToMany | CaseMatchOneToOne,
    categories: list[str],
) -> pd.DataFrame:
    """Compute standardized mean difference (SMD) per covariate before and
    after matching.

    Pre-matching SMD compares all cases against all background controls.
    Post-matching SMD compares the matched subset of cases against their
    matched controls.  Values near zero indicate good balance; the
    conventional threshold for "well-balanced" is |SMD| < 0.1.

    Numeric and boolean columns use Cohen's d (pooled-SD denominator).
    Non-numeric columns are skipped with a warning.

    :param focus: Metadata for all case samples (rows = samples)
    :type focus: pd.DataFrame

    :param background: Metadata for all control samples (rows = samples)
    :type background: pd.DataFrame

    :param casematch: Matching result (cases and their matched controls)
    :type casematch: CaseMatchOneToMany or CaseMatchOneToOne

    :param categories: Column names to include in the balance report
    :type categories: list[str]

    :returns: DataFrame with columns ``covariate``, ``smd_pre``, ``smd_post``
    :rtype: pd.DataFrame
    """
    matched_cases = focus.loc[list(casematch.cases)]
    matched_controls = background.loc[list(casematch.controls)]

    rows = []
    for cat in categories:
        if cat not in focus.columns or cat not in background.columns:
            warn(f"Category {cat!r} not found in both focus and background; skipping.")
            continue
        col_focus = focus[cat]
        if not (
            _is_numeric_or_bool(col_focus) and _is_numeric_or_bool(background[cat])
        ):
            warn(
                f"Category {cat!r} is not numeric or boolean; skipping SMD computation."
            )
            continue
        smd_pre = _smd(col_focus.astype(float), background[cat].astype(float))
        smd_post = _smd(
            matched_cases[cat].astype(float),
            matched_controls[cat].astype(float),
        )
        rows.append({"covariate": cat, "smd_pre": smd_pre, "smd_post": smd_post})

    return pd.DataFrame(rows, columns=["covariate", "smd_pre", "smd_post"])


def _is_numeric_or_bool(series: pd.Series) -> bool:
    """Return True if the series dtype is numeric or boolean."""
    return pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series)


def _smd(g1: pd.Series, g2: pd.Series) -> float:
    """Cohen's d with pooled-SD denominator."""
    if len(g1) < 2 or len(g2) < 2:
        warn(
            "SMD requires at least 2 samples per group; "
            f"got {len(g1)} and {len(g2)}. Returning NaN.",
            UserWarning,
            stacklevel=3,
        )
        return float("nan")
    mean1, mean2 = g1.mean(), g2.mean()
    var1, var2 = g1.var(ddof=1), g2.var(ddof=1)
    pooled_sd = np.sqrt((var1 + var2) / 2.0)
    if pooled_sd == 0:
        return 0.0
    return float((mean1 - mean2) / pooled_sd)


def _single_permanova(
    casematch: CaseMatchOneToOne,
    distance_matrix: DistanceMatrix,
    permutations: int,
    paired: bool = False,
    seed: np.random.SeedSequence | None = None,
) -> pd.Series:
    """Evaluate PERMANOVA on single case-control mapping.

    :param casematch: Mapping of cases to controls
    :type casematch: qupid.CaseMatchOneToOne

    :param distance_matrix: Distance matrix of cases and controls
    :type distance_matrix: skbio.DistanceMatrix

    :param permutations: Number of PERMANOVA permutations
    :type permutations: int

    :param paired: Whether to permute labels only within matched pairs
    :type paired: bool

    :param seed: Seed for this mapping's permutations, defaults to None
    :type seed: np.random.SeedSequence

    :returns: PERMANOVA results
    :rtype: pd.Series
    """
    cases, controls = zip(*sorted(casematch.pairs.items()))
    reused = {c for c, n in Counter(controls).items() if n > 1}
    if reused:
        raise ValueError(
            f"Controls {sorted(reused)} are matched to more than one case. "
            "PERMANOVA needs each control matched to exactly one case."
        )
    sample_ids = list(cases + controls)
    # Extract submatrix via numpy fancy indexing — skbio's Cython .filter()
    # rejects read-only mmap arrays passed by joblib's loky workers.
    id_to_idx = {sid: i for i, sid in enumerate(distance_matrix.ids)}
    missing = set(sample_ids) - id_to_idx.keys()
    if missing:
        raise MissingSamplesInDistanceMatrixError(missing)
    idx = [id_to_idx[s] for s in sample_ids]
    dm_arr = distance_matrix.data[np.ix_(idx, idx)].copy()
    sub_dm = DistanceMatrix(dm_arr, ids=sample_ids)
    k = len(cases)
    grouping = ["case"] * k + ["control"] * k

    if not paired:
        seed_kwarg = {} if seed is None else {"seed": int(seed.generate_state(1)[0])}
        return _skbio_permanova(
            sub_dm, grouping, permutations=permutations, **seed_kwarg
        )

    # Pseudo-F in numpy rather than skbio: skbio >= 0.7 sums s_W in an OpenMP
    # loop whose rounding varies between calls, which breaks exact ties
    # (e.g. swapping every pair gives the same partition as the observed).
    sq = dm_arr**2
    s_t = sq.sum() / 2 / (2 * k)

    def pseudo_f(case_pos: np.ndarray, ctrl_pos: np.ndarray) -> float:
        s_w = (
            sq[np.ix_(np.sort(case_pos), np.sort(case_pos))].sum()
            + sq[np.ix_(np.sort(ctrl_pos), np.sort(ctrl_pos))].sum()
        ) / (2 * k)
        with np.errstate(divide="ignore", invalid="ignore"):
            return float((s_t - s_w) / (s_w / (2 * k - 2)))

    result = _skbio_permanova(sub_dm, grouping, permutations=0)
    result["method name"] = "PERMANOVA (paired)"
    result["number of permutations"] = permutations
    if permutations > 0:
        # scipy enumerates all 2**k swaps instead of sampling when that is
        # no more than the requested permutations.
        exact = 2**k <= permutations
        test = ss.permutation_test(
            (np.arange(k), np.arange(k, 2 * k)),
            pseudo_f,
            permutation_type="samples",
            alternative="greater",
            vectorized=False,
            n_resamples=permutations,
            batch=1000,
            random_state=np.random.default_rng(seed),
        )
        null = test.null_distribution
        observed = pseudo_f(np.arange(k), np.arange(k, 2 * k))
        result["number of permutations"] = len(null)
        if exact:
            result["method name"] = "PERMANOVA (paired, exact)"
        if np.isnan(observed):
            result["p-value"] = np.nan
        elif np.isinf(observed):
            # scipy's tie tolerance computes inf - inf = NaN and counts no ties.
            hits = np.count_nonzero(null == observed)
            result["p-value"] = (
                hits / len(null) if exact else (hits + 1) / (len(null) + 1)
            )
        else:
            result["p-value"] = test.pvalue
    return result


def _single_univariate_test(
    casematch: CaseMatchOneToOne,
    values: pd.Series,
    test_fn: Callable,
    paired: bool = False,
) -> pd.Series:
    """Evaluate univariate test on single case-control mapping.

    :param casematch: Mapping of cases to controls
    :type casematch: qupid.CaseMatchOneToOne

    :param values: Numeric values to be used for statistical test
    :type values: pd.Series

    :param test_fn: Function to use for statistical test
    :type test_fn: Callable

    :param paired: If True, align values by matched pairing order
    :type paired: bool

    :returns: Test results
    :rtype: pd.Series
    """
    if paired:
        p = casematch.pairs
        # dict preserves insertion order (CPython 3.7+); keys/values are pairwise-aligned
        case_vals = values.loc[list(p.keys())].values.ravel()
        ctrl_vals = values.loc[list(p.values())].values.ravel()
    else:
        case_vals = values.loc[list(casematch.cases)].values.ravel()
        ctrl_vals = values.loc[list(casematch.controls)].values.ravel()
    try:
        res = test_fn(case_vals, ctrl_vals)
    except ValueError:
        return pd.Series(
            [float("nan"), float("nan")], index=["test_statistic", "p-value"]
        )
    return pd.Series([res.statistic, res.pvalue], index=["test_statistic", "p-value"])
