from llmsim.graph.trace import compare_with_trace


def test_compare_no_error_on_missing_trace():
    assert compare_with_trace(None, None, []) == []
