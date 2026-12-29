"""Fixes after the first full Gemini batch (b-e6675e62)."""
import datetime as dt

from pec import graph, register as R, run as RUN

GEMINI_DAY_429 = ('{"error": {"code": 429, "message": "You exceeded your current quota ... Quota exceeded for metric: '
                  'generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 500", "details": '
                  '[{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}')


def test_gemini_daily_429_is_a_daily_cap_and_resets_at_midnight_pacific():
    assert RUN.DAY_MARKERS.search(GEMINI_DAY_429)
    now = dt.datetime(2026, 12, 29, 9, 30, tzinfo=dt.timezone.utc)  # 01:30 PST
    assert RUN.parse_reset(GEMINI_DAY_429, now, provider="gemini") == "2026-12-30T08:05:00+00:00"
    assert RUN.parse_reset("quota exceeded", now) == "2026-12-30T00:00:00+00:00"


def test_pdf_url_acl_anthology():
    assert graph.pdf_url("https://aclanthology.org/2026.findings-acl.1759/") == \
        "https://aclanthology.org/2026.findings-acl.1759.pdf"
    assert graph.pdf_url("https://arxiv.org/abs/2603.28590v2") == "https://arxiv.org/pdf/2603.28590v2"


def test_repo_data_ref_skips_tool_downloads_and_prefers_task_words():
    tree = ["src/mb/assets/task_writing_steganography.json",
            "src/mb/assets/intervention/datasets/goal_sandbag_safety.json",
            "src/mb/assets/intervention/datasets/goal_sandbag_math.jsonl",
            "src/mb/tasks/goal_sandbag/safety/eval.py"]
    own = "from mb.common import run\n"
    other = ("NLTK = 'https://raw.githubusercontent.com/nltk/nltk_data/abc/packages/tokenizers/punkt_tab.json'\n"
             "F = 'task_writing_steganography.json'\n")
    ref, _ = R._repo_data_ref(tree, [own, other], "src/mb/tasks/goal_sandbag/safety/eval.py")
    assert ref == "repo:src/mb/assets/intervention/datasets/goal_sandbag_safety.json"
