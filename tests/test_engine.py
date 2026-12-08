# tests/test_engine.py
from llmsim.graph.infershape import ValidationIssue
from llmsim.util.io import issue_levels


def test_issue_levels():
    counts = issue_levels([ValidationIssue("error", "a", "m"),
                           ValidationIssue("info", "b", "n")])
    assert counts["error"] == 1 and counts["info"] == 1 and counts["warn"] == 0
