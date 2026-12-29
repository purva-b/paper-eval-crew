"""The id rule given to the Builder reproduces Prefetch's ids exactly."""

import hashlib
import json

from pec.nodes import prefetch as P


def _apply(rule, record):
    env = {"hashlib": hashlib, "json": json, "record": record}
    exec(rule["code"].split("#")[0].strip(), env)  # "id=..." assignment
    return env["id"]


def test_sha1_rule_matches_build_ids():
    rows = [{"Question": "What is APT?", "Answer": "A"}, {"Question": "What is C2?", "Answer": "B"}]
    ids, src = P.build_ids(rows)
    rule = P.id_rule(rows)
    assert src == "content_hash" and rule["kind"].startswith("sha1")
    assert [_apply(rule, r) for r in rows] == ids


def test_native_rule():
    rows = [{"id": "q1", "question": "a"}, {"id": "q2", "question": "b"}]
    ids, src = P.build_ids(rows)
    rule = P.id_rule(rows)
    if src == "native":
        assert [_apply(rule, r) for r in rows] == ids
