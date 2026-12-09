import itertools

import numpy as np
import pandas as pd
import pytest
from skbio import DistanceMatrix

from qupid import CaseMatchOneToMany
from qupid import stats
import qupid.casematch as mm

CASES = [f"case_{x}" for x in list("ABCDEFGH")]
CONTROLS = set([f"ctrl_{x}" for x in list("ABCDEFGHIJKLMNOP")])
N = len(CASES) + len(CONTROLS)
IDX = CASES + list(CONTROLS)


@pytest.fixture
def example_collection():
    cc_map = {case: CONTROLS for case in CASES}
    cm_all = CaseMatchOneToMany(cc_map)
    cm_coll = cm_all.create_matched_pairs(30)
    return cm_coll


@pytest.fixture
def example_dm(example_collection):
    rng = np.random.default_rng()
    values = rng.beta(1, 1, size=(N, N))
    dm = np.triu(values, 1) + np.triu(values, 1).T
    dm = DistanceMatrix(dm, ids=IDX)
    return dm


@pytest.fixture
def example_vals(example_collection):
    rng = np.random.default_rng()
    values = rng.gamma(2, size=N)
    values = pd.Series(values, index=IDX)
    return values


def test_permanova(example_collection, example_dm):
    pnova_res = stats.bulk_permanova(example_collection, example_dm)
    assert pnova_res.shape[0] == 30

    exp_cols = [
        "method_name",
        "test_statistic_name",
        "test_statistic",
        "r_squared",
        "p-value",
        "sample_size",
        "number_of_groups",
        "number_of_permutations",
    ]
    assert (pnova_res.columns == exp_cols).all()


def test_permanova_r_squared_from_sums_of_squares():
    coords = {"c0": 0.0, "c1": 1.0, "c2": 3.0, "t0": 2.0, "t1": 6.0, "t2": 7.0}
    ids = list(coords)
    x = np.array(list(coords.values()))
    dm = DistanceMatrix(np.abs(x[:, None] - x[None, :]), ids=ids)
    cm = mm.CaseMatchOneToOne({"c0": {"t0"}, "c1": {"t1"}, "c2": {"t2"}})

    def ss(group):
        d = dm.filter(group).data
        return (d**2).sum() / 2 / len(group)

    expected = 1 - (ss(ids[:3]) + ss(ids[3:])) / ss(ids)

    res = stats.bulk_permanova(mm.CaseMatchCollection([cm]), dm, permutations=0)
    assert res["r_squared"].iloc[0] == pytest.approx(expected)


needs_skbio_seed = pytest.mark.skipif(
    not stats._SKBIO_PERMANOVA_HAS_SEED,
    reason="this scikit-bio permanova has no seed argument",
)


@pytest.mark.parametrize("paired", [pytest.param(False, marks=needs_skbio_seed), True])
def test_permanova_seed_reproducible(example_collection, example_dm, paired):
    def run(seed, n_jobs=1):
        return stats.bulk_permanova(
            example_collection,
            example_dm,
            permutations=99,
            n_jobs=n_jobs,
            paired=paired,
            seed=seed,
        )["p-value"].sort_index()

    first = run(42)
    pd.testing.assert_series_equal(first, run(42, n_jobs=2))
    assert not first.equals(run(7))


def test_permanova_seed_unsupported_skbio(example_collection, example_dm, monkeypatch):
    real_permanova = stats._skbio_permanova

    def permanova_without_seed(*args, **kwargs):
        assert "seed" not in kwargs
        return real_permanova(*args, **kwargs)

    monkeypatch.setattr(stats, "_SKBIO_PERMANOVA_HAS_SEED", False)
    monkeypatch.setattr(stats, "_skbio_permanova", permanova_without_seed)
    with pytest.raises(ValueError, match="scikit-bio 0.6.3"):
        stats.bulk_permanova(example_collection, example_dm, permutations=9, seed=1)
    res = stats.bulk_permanova(example_collection, example_dm, permutations=9)
    assert res.shape[0] == 30
    res = stats.bulk_permanova(
        example_collection, example_dm, permutations=9, paired=True, seed=1
    )
    assert res.shape[0] == 30


def test_paired_permanova_columns(example_collection, example_dm):
    res = stats.bulk_permanova(
        example_collection, example_dm, permutations=9, paired=True
    )
    unpaired = stats.bulk_permanova(example_collection, example_dm, permutations=9)
    assert list(res.columns) == list(unpaired.columns)
    assert (res["method_name"] == "PERMANOVA (paired)").all()
    assert (res["test_statistic_name"] == "pseudo-F").all()
    assert (res["number_of_permutations"] == 9).all()
    assert (res["sample_size"] == 16).all()
    np.testing.assert_allclose(
        res["test_statistic"].sort_index(), unpaired["test_statistic"].sort_index()
    )


def test_paired_permanova_zero_permutations(example_collection, example_dm):
    res = stats.bulk_permanova(
        example_collection, example_dm, permutations=0, paired=True
    )
    unpaired = stats.bulk_permanova(example_collection, example_dm, permutations=0)
    assert res["p-value"].isna().all()
    assert res["r_squared"].notna().all()
    np.testing.assert_allclose(
        res["r_squared"].sort_index(), unpaired["r_squared"].sort_index()
    )


def test_paired_permanova_more_powerful_on_paired_data():
    rng = np.random.default_rng(0)
    k = 10
    centers = rng.normal(0, 5, size=(k, 3))
    shift = np.array([1.0, 0.0, 0.0])
    cases = centers + shift + rng.normal(0, 0.2, size=(k, 3))
    ctrls = centers + rng.normal(0, 0.2, size=(k, 3))
    points = np.vstack([cases, ctrls])
    ids = [f"case_{i}" for i in range(k)] + [f"ctrl_{i}" for i in range(k)]
    dm = DistanceMatrix(
        np.linalg.norm(points[:, None] - points[None, :], axis=-1), ids=ids
    )
    coll = mm.CaseMatchCollection(
        [mm.CaseMatchOneToOne({f"case_{i}": {f"ctrl_{i}"} for i in range(k)})]
    )

    def p_value(paired):
        seed = 0 if paired else None
        res = stats.bulk_permanova(coll, dm, permutations=999, paired=paired, seed=seed)
        return res["p-value"].iloc[0]

    assert p_value(paired=True) < 0.01 < p_value(paired=False)


def _paired_dm(k, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3, size=(k, 3))
    points = np.vstack([centers + 0.5, centers]) + rng.normal(0, 0.5, size=(2 * k, 3))
    ids = [f"case_{i}" for i in range(k)] + [f"ctrl_{i}" for i in range(k)]
    dm = DistanceMatrix(
        np.linalg.norm(points[:, None] - points[None, :], axis=-1), ids=ids
    )
    cm = mm.CaseMatchOneToOne({f"case_{i}": {f"ctrl_{i}"} for i in range(k)})
    return mm.CaseMatchCollection([cm]), dm


def test_paired_permanova_exact_matches_brute_force():
    k = 6
    coll, dm = _paired_dm(k)

    def pseudo_f(case_is_first):
        labels = ["case" if flip else "control" for flip in case_is_first]
        labels += ["control" if flip else "case" for flip in case_is_first]
        return stats._skbio_permanova(dm, labels, permutations=0)["test statistic"]

    observed = pseudo_f([True] * k)
    null = [pseudo_f(flips) for flips in itertools.product([True, False], repeat=k)]
    expected = np.mean(np.array(null) >= observed - 1e-12)

    res = stats.bulk_permanova(coll, dm, permutations=999, paired=True)
    assert res["method_name"].iloc[0] == "PERMANOVA (paired, exact)"
    assert res["number_of_permutations"].iloc[0] == 2**k
    assert res["p-value"].iloc[0] == pytest.approx(expected)


def test_paired_permanova_reports_sampled_permutations():
    coll, dm = _paired_dm(6)
    res = stats.bulk_permanova(coll, dm, permutations=50, paired=True, seed=1)
    assert res["method_name"].iloc[0] == "PERMANOVA (paired)"
    assert res["number_of_permutations"].iloc[0] == 50


@pytest.mark.parametrize(
    "permutations, method, count",
    [(64, "PERMANOVA (paired, exact)", 64), (63, "PERMANOVA (paired)", 63)],
)
def test_paired_permanova_exact_boundary(permutations, method, count):
    coll, dm = _paired_dm(6)
    res = stats.bulk_permanova(coll, dm, permutations=permutations, paired=True, seed=1)
    assert res["method_name"].iloc[0] == method
    assert res["number_of_permutations"].iloc[0] == count


def _degenerate_collection():
    cm = mm.CaseMatchOneToOne({f"c{i}": {f"t{i}"} for i in range(3)})
    return mm.CaseMatchCollection([cm]), [f"c{i}" for i in range(3)] + [
        f"t{i}" for i in range(3)
    ]


@pytest.mark.parametrize("permutations, expected", [(999, 2 / 8), (5, 3 / 6)])
def test_paired_permanova_infinite_f(permutations, expected):
    coll, ids = _degenerate_collection()
    groups = np.array([0, 0, 0, 1, 1, 1])
    dm = DistanceMatrix((groups[:, None] != groups[None, :]).astype(float), ids=ids)
    res = stats.bulk_permanova(coll, dm, permutations=permutations, paired=True, seed=0)
    assert np.isinf(res["test_statistic"].iloc[0])
    if permutations == 999:
        assert res["p-value"].iloc[0] == pytest.approx(expected)
    else:
        assert 1 / 6 <= res["p-value"].iloc[0] <= 1


def test_paired_permanova_undefined_f():
    coll, ids = _degenerate_collection()
    dm = DistanceMatrix(np.zeros((6, 6)), ids=ids)
    res = stats.bulk_permanova(coll, dm, permutations=999, paired=True)
    assert np.isnan(res["p-value"].iloc[0])


def test_permanova_rejects_negative_permutations(example_collection, example_dm):
    with pytest.raises(ValueError, match="permutations must be non-negative"):
        stats.bulk_permanova(example_collection, example_dm, -1, paired=True)


def test_permanova_rejects_reused_control():
    coll, dm = _paired_dm(3)
    cm = mm.CaseMatchOneToOne(
        {"case_0": {"ctrl_0"}, "case_1": {"ctrl_0"}, "case_2": {"ctrl_2"}}
    )
    with pytest.raises(ValueError, match=r"\['ctrl_0'\].*more than one case"):
        stats.bulk_permanova(mm.CaseMatchCollection([cm]), dm, permutations=0)


def test_permanova_r_squared_one_without_within_group_spread():
    ids = ["c0", "c1", "t0", "t1"]
    same = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 0, 0]])
    dm = DistanceMatrix(same.astype(float), ids=ids)
    cm = mm.CaseMatchOneToOne({"c0": {"t0"}, "c1": {"t1"}})
    res = stats.bulk_permanova(mm.CaseMatchCollection([cm]), dm, permutations=0)
    assert res["r_squared"].iloc[0] == 1.0


def test_permanova_rejects_negative_seed(example_collection, example_dm):
    with pytest.raises(ValueError, match="non-negative"):
        stats.bulk_permanova(example_collection, example_dm, paired=True, seed=-1)


@pytest.mark.parametrize("test", ["t", "mw"])
def test_univariate(example_collection, example_vals, test):
    res = stats.bulk_univariate_test(example_collection, example_vals, test)
    assert res.shape[0] == 30

    exp_cols = [
        "method_name",
        "test_statistic_name",
        "test_statistic",
        "p-value",
        "sample_size",
        "number_of_groups",
    ]
    assert (res.columns == exp_cols).all()


def test_univariate_sample_size_per_record():
    cm1 = mm.CaseMatchOneToOne(
        {"case_A": {"ctrl_A"}, "case_B": {"ctrl_B"}, "case_C": {"ctrl_C"}}
    )
    cm2 = mm.CaseMatchOneToOne({"case_A": {"ctrl_A"}, "case_B": {"ctrl_B"}})
    collection = mm.CaseMatchCollection([cm1, cm2])

    all_ids = ["case_A", "case_B", "case_C", "ctrl_A", "ctrl_B", "ctrl_C"]
    rng = np.random.default_rng(42)
    values = pd.Series(rng.normal(size=len(all_ids)), index=all_ids)

    res = stats.bulk_univariate_test(collection, values, test="t")
    assert set(res["sample_size"].values) == {6, 4}


@pytest.mark.parametrize(
    "test,expected_method,expected_stat",
    [
        ("paired-t", "paired-t", "t"),
        ("ttest-rel", "paired-t", "t"),
        ("wilcoxon", "wilcoxon", "W"),
        ("wilcoxon-sr", "wilcoxon", "W"),
    ],
)
def test_paired_test_runs(
    example_collection, example_vals, test, expected_method, expected_stat
):
    res = stats.bulk_univariate_test(example_collection, example_vals, test=test)
    assert res.shape[0] == 30
    exp_cols = [
        "method_name",
        "test_statistic_name",
        "test_statistic",
        "p-value",
        "sample_size",
        "number_of_groups",
    ]
    assert (res.columns == exp_cols).all()
    assert (res["method_name"] == expected_method).all()
    assert (res["test_statistic_name"] == expected_stat).all()


def test_invalid_test_name(example_collection, example_vals):
    with pytest.raises(ValueError, match="paired-t"):
        stats.bulk_univariate_test(example_collection, example_vals, test="nope")


def test_smd_columns():
    focus = pd.DataFrame({"age": [10.0, 20.0, 30.0]}, index=["c0", "c1", "c2"])
    background = pd.DataFrame(
        {"age": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]},
        index=["b0", "b1", "b2", "b3", "b4", "b5"],
    )
    casematch = mm.CaseMatchOneToOne({"c0": {"b0"}, "c1": {"b1"}, "c2": {"b2"}})
    result = stats.compute_covariate_balance(focus, background, casematch, ["age"])
    assert list(result.columns) == ["covariate", "smd_pre", "smd_post"]


def test_smd_zero_for_identical():
    vals = [1.0, 2.0, 3.0]
    focus = pd.DataFrame({"age": vals}, index=["c0", "c1", "c2"])
    background = pd.DataFrame({"age": vals}, index=["b0", "b1", "b2"])
    casematch = mm.CaseMatchOneToOne({"c0": {"b0"}, "c1": {"b1"}, "c2": {"b2"}})
    result = stats.compute_covariate_balance(focus, background, casematch, ["age"])
    age_row = result.loc[result["covariate"] == "age"].iloc[0]
    assert age_row["smd_pre"] == pytest.approx(0.0)


def test_smd_skips_nonnumeric():
    focus = pd.DataFrame({"grp": ["A", "B", "C"]}, index=["c0", "c1", "c2"])
    background = pd.DataFrame({"grp": ["A", "B", "C"]}, index=["b0", "b1", "b2"])
    casematch = mm.CaseMatchOneToOne({"c0": {"b0"}, "c1": {"b1"}, "c2": {"b2"}})
    with pytest.warns(UserWarning):
        result = stats.compute_covariate_balance(focus, background, casematch, ["grp"])
    assert len(result) == 0


def test_smd_skips_nonnumeric_background():
    focus = pd.DataFrame({"age": [10.0, 20.0, 30.0]}, index=["c0", "c1", "c2"])
    background = pd.DataFrame(
        {"age": ["10", "unknown", "30"]}, index=["b0", "b1", "b2"]
    )
    casematch = mm.CaseMatchOneToOne({"c0": {"b0"}, "c1": {"b1"}, "c2": {"b2"}})
    with pytest.warns(UserWarning, match="not numeric or boolean"):
        result = stats.compute_covariate_balance(focus, background, casematch, ["age"])
    assert len(result) == 0


def test_smd_single_pair_warns_and_returns_nan():
    focus = pd.DataFrame({"age": [10.0, 20.0]}, index=["c0", "c1"])
    background = pd.DataFrame({"age": [10.0, 30.0]}, index=["b0", "b1"])
    casematch = mm.CaseMatchOneToOne({"c0": {"b0"}})
    with pytest.warns(UserWarning, match="at least 2 samples per group"):
        result = stats.compute_covariate_balance(focus, background, casematch, ["age"])
    assert np.isnan(result.loc[0, "smd_post"])


def test_smd_post_better_than_pre():
    focus = pd.DataFrame({"age": [10.0, 10.0, 10.0]}, index=["c0", "c1", "c2"])
    background = pd.DataFrame(
        {"age": [10.0, 10.0, 10.0, 50.0, 50.0, 50.0]},
        index=["b0", "b1", "b2", "b3", "b4", "b5"],
    )
    casematch = mm.CaseMatchOneToOne({"c0": {"b0"}, "c1": {"b1"}, "c2": {"b2"}})
    result = stats.compute_covariate_balance(focus, background, casematch, ["age"])
    age_row = result.loc[result["covariate"] == "age"].iloc[0]
    assert abs(age_row["smd_post"]) < abs(age_row["smd_pre"])


def test_single_permanova_fields():
    exp_fields = {
        "method name",
        "test statistic name",
        "sample size",
        "number of groups",
        "test statistic",
        "p-value",
        "number of permutations",
    }
    cm = mm.CaseMatchOneToOne({"c0": {"t0"}, "c1": {"t1"}, "c2": {"t2"}})
    all_ids = ["c0", "c1", "c2", "t0", "t1", "t2"]
    rng = np.random.default_rng(0)
    dm_arr = np.zeros((6, 6))
    for i in range(6):
        for j in range(i + 1, 6):
            v = rng.random()
            dm_arr[i, j] = dm_arr[j, i] = v
    dm = DistanceMatrix(dm_arr, ids=all_ids)
    result = stats._single_permanova(cm, dm, permutations=99)
    assert set(result.index) == exp_fields


def test_single_permanova_matches_skbio():
    rng = np.random.default_rng(42)
    n = 10
    ids = [f"s{i}" for i in range(n)]
    raw = rng.random((n, n))
    dm_arr = np.triu(raw, 1) + np.triu(raw, 1).T
    dm = DistanceMatrix(dm_arr, ids=ids)
    cm = mm.CaseMatchOneToOne({f"s{i}": {f"s{i+5}"} for i in range(5)})
    result = stats._single_permanova(cm, dm, permutations=99)
    assert result["test statistic"] > 0
    assert 0.0 < result["p-value"] <= 1.0
