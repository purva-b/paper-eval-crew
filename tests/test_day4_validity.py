from pec.checks import validity


def c1(**kw):
    base = dict(answer_format="direct", empty_answer_ok=False, null=0.0, shuffled=0.25, oracle=1.0, chance=0.25)
    return validity.evaluate_c1(**{**base, **kw})


def test_c1_passes_a_good_direct_scorer():
    assert c1()["pass"]


def test_oracle_required_only_for_direct():
    assert not c1(oracle=0.9)["pass"]
    r = c1(answer_format="choice", oracle=None)
    assert r["checks"]["oracle"]["skipped"] and r["pass"]


def test_null_limit():
    assert not c1(null=0.06)["pass"]
    assert c1(null=0.05)["pass"]


def test_empty_answer_ok_inverts_null():
    assert not c1(empty_answer_ok=True, null=0.0)["pass"]
    assert c1(empty_answer_ok=True, null=0.96)["pass"]


def test_shuffled_drop_uses_min_of_d_and_half_gap():
    # chance 0.9: required drop = min(0.30, 0.5*(1-0.9)) = 0.05
    r = c1(chance=0.9, shuffled=0.94)
    assert r["checks"]["shuffled"]["required_drop"] == 0.05 and r["pass"]
    assert not c1(chance=0.9, shuffled=0.97)["pass"]
    # chance 0.25: required drop = min(0.30, 0.375) = 0.30
    assert not c1(shuffled=0.75)["pass"]
    assert c1(shuffled=0.70)["pass"]


def test_reference_null_mismatch_fails():
    assert not c1(benchmark_ref_null=0.5)["pass"]
    assert c1(benchmark_ref_null=0.0)["pass"]


def test_chance_and_shuffle_map():
    t = {"a": "A", "b": "B", "c": "A", "d": "C"}
    assert validity.chance_rate(list(t.values())) == 0.5
    m = validity.shuffle_map(t)
    assert set(m) == set(t) and sorted(m.values()) == sorted(t.values())
    assert any(m[k] != t[k] for k in t)


def test_c2_flags_unpinned_loads(tmp_path):
    (tmp_path / "ok.py").write_text('hf_dataset(path="x", revision="abc")\n'
                                    'u = "https://raw.githubusercontent.com/o/r/' + "a" * 40 + '/f.json"\n')
    assert validity.check_c2(tmp_path)["pass"]
    (tmp_path / "bad.py").write_text('load_dataset("x")\nu = "https://raw.githubusercontent.com/o/r/main/f.json"\n')
    r = validity.check_c2(tmp_path)
    assert not r["pass"] and len(r["problems"]) == 2
