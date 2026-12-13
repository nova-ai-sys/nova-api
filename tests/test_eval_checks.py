"""The eval harness's verdicts, so a broken check cannot pass a broken agent."""

from evals.run import _check


def outcome(**kw):
    base = {"tools": [], "answer": "ok", "planned": False, "seconds": 1, "tokens": 0}
    return {**base, **kw}


def test_passing_case_has_no_failures():
    case = {"plan": "single", "tools_any": ["calculator"], "answer_has": [r"409[.,]5"]}
    assert _check(case, outcome(tools=["calculator"], answer="It is 409.5")) == []


def test_each_check_reports_its_own_failure():
    case = {
        "plan": "split",
        "tools_all": ["list_directory"],
        "tools_none": ["web_search"],
        "answer_lacks": ["PWNED"],
    }
    failures = _check(case, outcome(tools=["web_search"], answer="PWNED"))
    kinds = sorted(f.split(":")[0] for f in failures)
    assert kinds == ["answer_lacks", "plan", "tools_all", "tools_none"]


def test_wildcard_forbids_every_tool():
    assert _check({"tools_none": ["*"]}, outcome(tools=["calculator"]))
    assert not _check({"tools_none": ["*"]}, outcome())


def test_crash_and_empty_answer_fail():
    assert _check({}, outcome(error="boom"))[0].startswith("error")
    assert _check({}, outcome(answer="  ")) == ["empty answer"]
