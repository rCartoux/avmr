import numpy as np

from run_experiments import CULTURES, RULES, Task, collect, evaluate, run_chunk
from src.tau_calibration import calibrate
from summarize_experiments import SUMMARY_FIELDS, equal_share, load_runs, multiple_share


def test_profile_and_archive_keep_all_rule_masks():
    task = Task("ic", 3, 5, 5, 0, 0, 1.0, (0.2, 1 / 3), 0, 1)
    _, (rec,) = run_chunk(task)
    data = collect([rec], 1, 1, 2, [(0, 0)])
    assert set(rec) == set(data) == {
        "n_active", "largest_bloc", "exact_ties", "missing", "cyclic", "smith_sc", "graph_bound",
        "smith_mask", "defeated_mask", "acyclic_defeated_mask", "winners", "filter",
        "approved_share",
    }
    assert data["winners"].shape == (1, 1, 2, 14)
    assert len(set(RULES)) == 14
    np.testing.assert_array_equal(data["winners"][0, 0], rec["winners"])
    assert data["largest_bloc"][0, 0] == 1  # one voter per archetype in IC


def test_abstentions_do_not_change_simulated_rule_outcomes_or_approval_shares():
    u = np.array([[0.8, 0.4, 0.2], [0.6, 0.9, 0.1], [0.3, 0.7, 0.5]])
    taus = np.array([0.2, 1 / 3, 0.5])
    with_abstentions = np.vstack((u, np.full((7, 3), 0.4)))
    expected = evaluate(u, taus, CULTURES["iwo"], check=True)
    actual = evaluate(with_abstentions, taus, CULTURES["iwo"], check=True)
    for field in expected:
        np.testing.assert_array_equal(actual[field], expected[field], err_msg=field)


def test_calibration_weights_active_archetypes_by_bloc_size():
    def generator(*args, **kwargs):
        u = np.array([[3.0, 1.0], [1.0, 1.0], [4.0, 1.0]])
        return None, None, u, None, np.array([3, 10, 1]), None

    cal = calibrate(generator, 2, 14, 3, 1, 0, 1)
    np.testing.assert_allclose(cal.ratios, [0.2, 0.25, 0.75, 0.8])
    np.testing.assert_allclose(cal.share(np.array([0.25, 0.5, 0.8])), [7/8, 1/2, 1/8])


def test_extra_fields_are_not_loaded_and_agreement_requires_exact_sets(tmp_path):
    # Two equal sets (one of them tied), a proper subset, and a different
    # set of the same size. A tie in AV need not remain a tie in AV–MR.
    w = np.array([[[[1, 1]], [[3, 3]], [[3, 1]], [[3, 5]]]], dtype=np.uint16)
    d = dict.fromkeys(SUMMARY_FIELDS, np.array(0))
    d.update(culture="ic", sweep="tau", n_voters=1000, strict=True,
             rules=["AV", "AVMR-abs"], winners=w)
    path = tmp_path / "legacy.npz"
    # Object arrays would fail with allow_pickle=False if accessed.
    np.savez(path, **d, unused_payload=np.array(None, dtype=object))
    run, = load_runs(str(path))
    assert set(run.data) == set(SUMMARY_FIELDS)
    np.testing.assert_array_equal(equal_share(run, "AV", "AVMR-abs"), [[0.5]])
    np.testing.assert_array_equal(multiple_share(run, "AV"), [[0.75]])
    np.testing.assert_array_equal(multiple_share(run, "AVMR-abs"), [[0.5]])
