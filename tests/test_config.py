from closed_loop.config import PROVENANCE, Config, all_parameter_names, parameters_needing_review


def test_every_parameter_has_a_source():
    missing = [n for n in all_parameter_names() if n not in PROVENANCE]
    assert not missing, f"add provenance for: {missing}"


def test_no_stale_provenance_entries():
    names = set(all_parameter_names())
    assert not [k for k in PROVENANCE if k not in names]


def test_every_safety_number_needs_clinical_review():
    safety = [n for n in all_parameter_names() if n.startswith("safety.")]
    assert set(safety) <= set(parameters_needing_review())


def test_statuses_are_known():
    allowed = {"published", "team-default", "needs-review", "device", "developer"}
    assert {s for s, _ in PROVENANCE.values()} <= allowed
