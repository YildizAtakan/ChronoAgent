import json
from http.client import IncompleteRead
from io import BytesIO
from urllib.error import URLError

import pytest

from chronoagent.evaluation import summarize
from chronoagent.ollama import Ollama, OllamaError


def test_usage_includes_truncated_model_replies_and_keeps_missing_counts_unknown(monkeypatch):
    payloads = iter([
        {"message": {"content": "{"}, "done_reason": "length", "prompt_eval_count": 82, "eval_count": 192},
        {"message": {"content": "{}"}, "done_reason": "stop", "eval_count": 3},
    ])
    requests = []
    def respond(request, timeout):
        requests.append(json.loads(request.data))
        return BytesIO(json.dumps(next(payloads)).encode())
    monkeypatch.setattr("chronoagent.ollama.urlopen", respond)
    usage = []
    model = Ollama("local")
    assert model([], {}, usage=usage) == {}
    assert [request["options"].pop("num_predict") for request in requests] == [192, 384]
    assert requests[0] == requests[1]
    assert usage == [
        {"prompt_tokens": 82, "generated_tokens": 192, "done_reason": "length", "retry_with_output_tokens": 384},
        {"prompt_tokens": None, "generated_tokens": 3, "done_reason": "stop"},
    ]

    row = {"answered": False, "exact": 0, "w5": 0, "w25": 0, "iou": 0, "seconds": 1,
           "status": "review", "model_calls": 2, "model_invocations": 1, "call_usage": usage}
    result = summarize([row])
    assert result["total_transport_retries"] == 0 and result["total_output_budget_retries"] == 1
    assert result["total_prompt_tokens"] is None
    assert result["total_generated_tokens"] == 195
    del row["call_usage"]
    assert summarize([row])["total_generated_tokens"] is None
    assert summarize([row])["total_transport_retries"] is None
    row["model_calls"] = row["model_invocations"] = 0
    assert summarize([row])["total_generated_tokens"] == 0


def test_disconnected_generation_retries_same_request_with_unknown_usage(monkeypatch):
    calls = []

    def respond(request, timeout):
        calls.append(request.data)
        if len(calls) == 1:
            raise IncompleteRead(b"partial")
        return BytesIO(b'{"message":{"content":"{}"},"prompt_eval_count":7,"eval_count":2}')

    monkeypatch.setattr("chronoagent.ollama.urlopen", respond)
    usage = []
    assert Ollama("local")([], {}, usage=usage) == {}
    assert len(calls) == 2 and calls[0] == calls[1]
    assert usage[0] == {"prompt_tokens": None, "generated_tokens": None, "done_reason": "disconnected"}
    assert usage[1]["generated_tokens"] == 2


@pytest.mark.parametrize(("failure", "attempts"), [
    (URLError(ConnectionResetError()), 2), (URLError(ConnectionRefusedError()), 1),
    (TimeoutError(), 1),
])
def test_transport_retry_is_bounded(monkeypatch, failure, attempts):
    calls = []

    def fail(request, timeout):
        calls.append(request)
        raise failure

    monkeypatch.setattr("chronoagent.ollama.urlopen", fail)
    with pytest.raises(OllamaError):
        Ollama("local")([], {})
    assert len(calls) == attempts


@pytest.mark.parametrize("first", [b'{"mess', b'{"done":false,"message":{"content":"{}"}}',
                                   b'{"message":{"content":null}}'])
def test_incomplete_responses_are_retried_and_recorded(monkeypatch, first):
    upstream = iter([first, b'{"done":true,"message":{"content":"{}"},"eval_count":2}'])
    def respond(request, timeout):
        return BytesIO(next(upstream))

    monkeypatch.setattr("chronoagent.ollama.urlopen", respond)
    usage = []
    model = Ollama("local")
    assert model([], {}, usage=usage) == {}
    assert usage[0]["done_reason"] == "invalid_response"
    assert usage[0]["generated_tokens"] is None and usage[1]["generated_tokens"] == 2


def test_incomplete_chat_fails_after_two_attempts_and_service_errors_surface(monkeypatch):
    calls = []
    def respond(request, timeout):
        calls.append(request.data)
        return BytesIO(b'{"done":false,"message":{"content":"{}"}}')
    monkeypatch.setattr("chronoagent.ollama.urlopen", respond)
    with pytest.raises(OllamaError, match="incomplete"):
        Ollama("local")([], {})
    assert len(calls) == 2

    monkeypatch.setattr("chronoagent.ollama.urlopen", lambda *_args, **_kwargs: BytesIO(b'{"error":"missing model"}'))
    with pytest.raises(OllamaError, match="missing model"):
        Ollama("local")([], {})

@pytest.mark.parametrize(("reply", "reason", "expected", "attempts"), [
    ("{", "length", None, 2), ("{", "stop", None, 1), ("{}", "length", {}, 1),
])
def test_budget_recovery_only_retries_unparseable_length_limited_json(monkeypatch, reply, reason, expected, attempts):
    def respond(request, timeout):
        return BytesIO(json.dumps({"message": {"content": reply}, "done_reason": reason}).encode())
    monkeypatch.setattr("chronoagent.ollama.urlopen", respond)
    usage = []
    assert Ollama("local")([], {}, usage=usage) == expected
    assert len(usage) == attempts
    assert "retry_with_output_tokens" not in usage[-1]


@pytest.mark.parametrize("failure", [TimeoutError("read timed out"), URLError(TimeoutError())])
def test_chat_timeout_reports_configured_limit_and_records_one_attempt(monkeypatch, failure):
    limits = []
    def respond(request, timeout):
        limits.append(timeout)
        raise failure
    monkeypatch.setattr("chronoagent.ollama.urlopen", respond)
    usage = []
    with pytest.raises(OllamaError, match="socket timeout 420s"):
        Ollama("local", timeout=420)([], {}, usage=usage)
    assert limits == [420]
    assert usage == [{"prompt_tokens": None, "generated_tokens": None, "done_reason": "timeout"}]


def test_expression_scores_weight_repeated_wording_once_and_keep_abstentions():
    rows = [{"answered": answered, "exact": int(answered), "w5": 1 if answered else 0, "w25": int(answered),
             "iou": int(answered), "error": 0 if answered else None, "seconds": 0, "model_calls": 0,
             "status": "predicted" if answered else "review", "expression_key": key}
            for key, answered in [("1900?", True), ("1900?", True), ("1900?", False), ("1910?", False)]]
    summary = summarize(rows)
    assert summary["exact"] == 0.5
    assert summary["expression_macro"] == {"expressions": 2, "coverage": 1/3, "exact": 1/3, "w5": 1/3}
    del rows[0]["expression_key"]
    assert "expression_macro" not in summarize(rows)


def test_summarize_empty_score_inverted_and_single_pass_ollama_error():
    from chronoagent.data.records import Record
    from chronoagent.evaluation import score, single_pass
    from chronoagent.evidence import Result

    empty = summarize([])
    assert empty["n"] == 0 and empty["coverage"] == 0.0 and empty["median_seconds"] is None

    rec = Record("met", "1", "1850", 1850, 1850)
    assert score(rec, Result("predicted", 1860, 1850, "inverted", []))["answered"] is False

    def fail(*_args):
        raise OllamaError("timeout")

    res = single_pass(fail, rec)
    assert res.status == "failed" and res.begin is None and "timeout" in res.reason


def test_counting_model_tracks_invocations_retries_and_usage(monkeypatch):
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_single_model_eval.py"
    spec = importlib.util.spec_from_file_location("run_single_model_eval", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    payloads = iter([
        {"message": {"content": "{"}, "done_reason": "length", "prompt_eval_count": 40, "eval_count": 192},
        {"message": {"content": "{}"}, "done_reason": "stop", "prompt_eval_count": 40, "eval_count": 8},
    ])
    monkeypatch.setattr("chronoagent.ollama.urlopen", lambda _req, timeout: BytesIO(json.dumps(next(payloads)).encode()))
    cm = mod.CountingModel(Ollama("local"))
    assert cm([], {}) == {}
    assert cm.invocations == 1 and cm.calls == 2 and len(cm.usage) == 2
    cm.reset()
    assert cm.invocations == 0 and cm.calls == 0 and cm.usage == []

    with pytest.raises(ValueError, match="model"):
        Ollama("   ")
    with pytest.raises(ValueError, match="url"):
        Ollama("local", url="")
    with pytest.raises(ValueError, match="num_ctx"):
        Ollama("local", num_ctx=0)


def test_single_pass_validation_and_ollama_http_errors(monkeypatch):
    from urllib.error import HTTPError

    from chronoagent.data.records import Record
    from chronoagent.evaluation import single_pass
    from chronoagent.memory import ConventionMemory
    from chronoagent.ollama import positive_seconds

    rec = Record("met", "1", "ca. 1850", 1845, 1855)
    mem = ConventionMemory([Record("met", "p1", "ca. 1840", 1835, 1845)])

    # Valid prediction and review with memory
    ok = single_pass(lambda *_: {"begin": 1845, "end": 1855, "reason": "Matches peer."}, rec, memory=mem)
    assert ok.status == "predicted" and (ok.begin, ok.end) == (1845, 1855)
    rev = single_pass(lambda *_: {"begin": None, "end": None, "reason": "Insufficient evidence."}, rec)
    assert rev.status == "review" and rev.begin is None

    # All invalid shapes
    bad_cases = [
        ("not-a-dict", "response_shape"),
        ({"begin": 1850, "end": 1850, "reason": "   "}, "blank_reason"),
        ({"begin": 1850, "end": None, "reason": "partial"}, "partial_interval"),
        ({"begin": 1860, "end": 1850, "reason": "reversed"}, "reversed_interval"),
        ({"begin": True, "end": 1850, "reason": "bool"}, "endpoint_type"),
    ]
    for reply, expected_err in bad_cases:
        res = single_pass(lambda *_, r=reply: r, rec)
        assert res.status == "invalid" and res.trace[0]["error"] == expected_err

    # Ollama HTTPError + positive_seconds + think=True budget
    def http_fail(req, timeout):
        raise HTTPError(req.full_url, 500, "Server Error", {}, BytesIO(b"model crashed"))

    monkeypatch.setattr("chronoagent.ollama.urlopen", http_fail)
    with pytest.raises(OllamaError, match="HTTP 500: model crashed"):
        Ollama("local", think=True)([], {})
    assert Ollama("local", think=True).output_tokens == 1024
    assert positive_seconds("30") == 30
    with pytest.raises(ValueError):
        positive_seconds("0")


def test_score_metrics_and_unfinished_range_reporting():
    from chronoagent.data.records import Record
    from chronoagent.evaluation import reported_expr_type, score
    from chronoagent.evidence import Result

    gold = Record("met", "1", "ca. 1850", 1845, 1855)
    assert score(gold, Result("predicted", 1845, 1855, "exact", [])) == {
        "answered": True, "exact": 1, "w5": 1, "w25": 1, "iou": 1.0, "error": 0.0,
    }
    w5_hit = score(gold, Result("predicted", 1850, 1855, "5y off", []))
    assert w5_hit["exact"] == 0 and w5_hit["w5"] == 1 and w5_hit["w25"] == 1
    assert w5_hit["iou"] == 6 / 11 and w5_hit["error"] == 2.5

    disjoint = score(gold, Result("predicted", 1900, 1910, "far", []))
    assert disjoint["w25"] == 0 and disjoint["iou"] == 0.0 and disjoint["error"] == 55.0

    assert reported_expr_type("1853–") == "open_ended"
