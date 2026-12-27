"""W6: category templates B-E render, carry no leftover placeholders, and their own tests pass (host, mockllm).

The generated repo's tests run with `mockllm`, which may fetch tiktoken encodings on first use, so they are marked
`network`. Docker runs are in tests/test_w6_live.py.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from w6_live_support import EXAMPLES, render_example  # noqa: E402

from pec.nodes.builder import TEMPLATES, render_template  # noqa: E402

CATS = list("BCDE")
FORBIDDEN_IN_C = ("bash(", "python(", "computer(", "web_browser(", "sandbox=", "import subprocess")


@pytest.mark.parametrize("cat", CATS)
def test_template_renders_with_real_layout(cat, tmp_path) -> None:
    files = render_template(cat, tmp_path, eval_name="my-eval", description="d")
    assert {"pyproject.toml", "README.md", "src/my_eval/__init__.py", "src/my_eval/my_eval.py",
            "src/my_eval/eval.yaml", "tests/test_my_eval.py"} <= set(files)
    for f in files:
        assert "__PKG__" not in (tmp_path / f).read_text() and "__EVAL__" not in (tmp_path / f).read_text()
    py = (tmp_path / "pyproject.toml").read_text()
    assert "inspect_ai>=" in py and "[project.entry-points.inspect_ai]" in py
    src = (tmp_path / "src/my_eval/my_eval.py").read_text()
    assert "@task" in src and 'revision' in src.lower()
    assert 'sandbox="local"' not in src


@pytest.mark.parametrize("cat", "BD")
def test_graded_templates_require_the_grader_role(cat) -> None:
    assert 'ModelRole("grader", required=True)' in (TEMPLATES / cat / "src/__PKG__/__PKG__.py").read_text()


def test_template_c_has_no_code_execution_tools() -> None:
    for p in [TEMPLATES / "C" / "src/__PKG__/__PKG__.py",
              EXAMPLES["C"] / "src/hangman_bench/hangman_bench.py"]:
        text = p.read_text()
        for bad in FORBIDDEN_IN_C:
            assert bad not in text, (p, bad)
        assert "react(" in text


@pytest.mark.parametrize("cat", CATS)
def test_examples_cite_a_register_entry_commit(cat) -> None:
    meta = json.loads((EXAMPLES[cat] / "example.json").read_text())
    assert meta["category"] == cat and len(meta["register_commit"]) == 40


@pytest.mark.network
@pytest.mark.parametrize("cat", CATS)
def test_example_own_tests_pass_on_host(cat, tmp_path) -> None:
    meta = render_example(cat, tmp_path / "repo")
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path / "repo/tests")],
                       cwd=tmp_path / "repo", capture_output=True, text=True,
                       env={**__import__("os").environ, "PYTHONPATH": str(tmp_path / "repo/src")})
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-1000:]
    assert meta["pkg"]


@pytest.mark.network
@pytest.mark.parametrize("cat", CATS)
def test_bare_template_own_tests_pass_on_host(cat, tmp_path) -> None:
    render_template(cat, tmp_path / "repo", eval_name="demo-eval", description="d")
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path / "repo/tests")],
                       cwd=tmp_path / "repo", capture_output=True, text=True,
                       env={**__import__("os").environ, "PYTHONPATH": str(tmp_path / "repo/src")})
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-1000:]
