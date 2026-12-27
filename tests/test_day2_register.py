import textwrap
from pathlib import Path

from pec import register as R
from pec.nodes import scout

SHA = "a" * 40


class Fake:
    def __init__(self, files, tree=None, hf=None, lic="MIT", urls=True):
        self.files, self._tree, self.hf, self.lic, self.urls = files, tree, hf or {}, lic, urls

    def tree(self, repo, sha):
        return self._tree if self._tree is not None else list(self.files)

    def text(self, repo, sha, path):
        return self.files.get(path)

    def repo_license(self, repo):
        return self.lic

    def hf_info(self, ident):
        return self.hf.get(ident)

    def url_ok(self, url):
        return self.urls


def entry(**kw):
    e = dict(entry="x", arxiv="https://arxiv.org/abs/1", task_name="x", task_path="src/x/x.py",
             repo_url="https://github.com/o/r", commit=SHA)
    e.update(kw)
    return e


def test_parse_entry():
    raw = textwrap.dedent("""
        tasks:
        - name: t
          task_path: src/t.py
        arxiv: https://arxiv.org/abs/1
        source:
          repository_url: https://github.com/o/r
          repository_commit: %s
        """ % SHA)
    e = R.parse_entry("t", raw)
    assert e["commit"] == SHA and e["task_name"] == "t" and R.repo_slug(e["repo_url"]) == "o/r"


def test_hf_pass_and_license():
    src = 'DATASET_PATH = "org/ds"\nhf_dataset(path=DATASET_PATH, split="test", revision="%s")' % SHA
    f = Fake({"src/x/x.py": src}, hf={"org/ds": {"cardData": {"license": "mit"}, "sha": SHA}})
    r = R.inspect_entry(entry(), f)
    assert r.static_status == "pass" and r.license == "mit" and r.dataset_ref == "hf:org/ds"
    assert r.grader_choice == "none"


def test_missing_arxiv_and_bad_commit():
    r = R.inspect_entry(entry(arxiv=None), Fake({"src/x/x.py": ""}))
    assert "no_arxiv" in r.reasons and r.static_status == "fail"
    r = R.inspect_entry(entry(commit="abc"), Fake({}))
    assert r.reasons == ["bad_commit"]


def test_gated_unreachable_and_not_found():
    src = 'hf_dataset("org/ds", split="test")'
    assert "data_gated" in R.inspect_entry(entry(), Fake({"src/x/x.py": src}, hf={"org/ds": {"gated": "auto"}})).reasons
    assert "data_unreachable" in R.inspect_entry(entry(), Fake({"src/x/x.py": src}, hf={"org/ds": {"_status": 404}})).reasons
    assert "data_not_found" in R.inspect_entry(entry(), Fake({"src/x/x.py": "print(1)"})).reasons


def test_repo_data_and_local_loader_not_hf():
    src = 'from x.dataset import load_dataset\nds = load_dataset("x")'
    f = Fake({"src/x/x.py": src, "src/x/dataset/x.csv": "a,b"}, lic="MIT")
    r = R.inspect_entry(entry(), f)
    assert r.dataset_ref == "repo:src/x/dataset/x.csv" and r.license == "repo:MIT"


def test_url_with_constant_and_graders():
    src = 'REV = "abc"\nURL = "https://h/{REV}/d.jsonl"\nmodel_graded_qa(model="openai/gpt-4o")'
    r = R.inspect_entry(entry(), Fake({"src/x/x.py": src}))
    assert r.dataset_ref == "url:https://h/abc/d.jsonl" and r.grader_choice == "hard_coded"
    assert R.find_grader(['get_model(role="grader")']) == "model_role"
    assert R.find_grader(["model_graded_fact()"]) == "default_model"
    assert R.find_grader(["choice()"]) == "none"


def test_license_unknown_is_note_not_failure():
    f = Fake({"src/x/x.py": 'hf_dataset("o/d")'}, hf={"o/d": {"cardData": {"license": "unknown"}}})
    r = R.inspect_entry(entry(), f)
    assert r.static_status == "pass" and r.notes == ["license_unknown"]


def test_scan_categories_and_store(tmp_path):
    md = "| A | Text | 2 | x1, x2 |\n| B | Model | 1 | y |\n"
    p = tmp_path / "c.md"
    p.write_text(md)
    assert R.load_scan_categories(p) == {"x1": "A", "x2": "A", "y": "B"}
    from pec.store import connect
    db = connect(tmp_path / "t.sqlite")
    res = R.inspect_entry(entry(), Fake({"src/x/x.py": 'hf_dataset("o/d")'}, hf={"o/d": {"cardData": {"license": "mit"}}}), "A")
    R.store_results(db, [res])
    row = db.execute("select static_status, scan_category, reference_status from register_checks").fetchone()
    assert row == ("pass", "A", None)
    assert "1 of 1 entries pass" in R.render_markdown([res])


def test_scout_never_stops_on_license(tmp_path):
    f = Fake({"src/x/x.py": 'hf_dataset("o/d")'}, hf={"o/d": {"cardData": {}, "sha": SHA}}, lic=None)
    out = scout.run(entry(), tmp_path / "run", f)
    assert out["in_register"] and out["dataset_reachable"] and out["license"] is None
    assert out["dataset_ref"] == f"hf:o/d@{SHA}"
    assert (tmp_path / "run" / "scout.json").exists()
