from pathlib import Path
from xml.etree import ElementTree

import pytest

from scripts.ci_test_shards import (
    balanced_shards,
    junit_key,
    merge_reports,
    pytest_arguments,
    report_cases,
)


def write_report(output: Path, nodes: list[str], outcome: str = "") -> None:
    suite = ElementTree.Element("testsuite")
    for nodeid in nodes:
        classname, name = junit_key(nodeid)
        case = ElementTree.SubElement(suite, "testcase", classname=classname, name=name, time="1")
        if outcome:
            ElementTree.SubElement(case, outcome)
    ElementTree.ElementTree(suite).write(output)


def test_balances_individual_tests_without_losing_unseen_cases() -> None:
    nodes = [f"tests/sub/test_cases.py::TestCases::test_run[{index}::value]" for index in range(8)]
    timings = {junit_key(nodeid): duration for nodeid, duration in zip(nodes, (9, 8, 7, 6, 5, 4))}
    plan = balanced_shards(nodes, timings, 4)
    assert sorted(nodeid for shard in plan for nodeid in shard) == sorted(nodes)
    assert all(shard == sorted(shard, key=nodes.index) for shard in plan)
    assert (
        max(sum(timings.get(junit_key(nodeid), 0.05) for nodeid in shard) for shard in plan) == 11
    )
    assert junit_key(nodes[0]) == ("tests.sub.test_cases.TestCases", "test_run[0::value]")


def test_merges_expectations_and_preserves_skips(tmp_path: Path) -> None:
    nodes = ["tests/test_first.py::test_one", "tests/test_second.py::test_two"]
    reports = [tmp_path / "first.xml", tmp_path / "second.xml"]
    write_report(reports[0], nodes[:1])
    write_report(reports[1], nodes[1:], "skipped")
    combined = tmp_path / "combined.xml"
    merge_reports([[nodeid] for nodeid in nodes], reports, combined)
    assert [row.attrib["name"] for row in report_cases(combined)] == ["test_one", "test_two"]
    assert ElementTree.parse(combined).getroot()[0].attrib["skipped"] == "1"


def test_keeps_small_files_together_and_splits_heavy_files() -> None:
    small = ["tests/test_small.py::test_one", "tests/test_small.py::test_two"]
    heavy = [f"tests/test_heavy.py::test_run[{index}]" for index in range(4)]
    nodes = small + heavy
    timings = {junit_key(nodeid): 10 for nodeid in heavy}
    plan = balanced_shards(nodes, timings, 4)
    assert sorted(nodeid for shard in plan for nodeid in shard) == sorted(nodes)
    assert pytest_arguments(nodes, plan[0]) == ["tests/test_small.py", heavy[0]]
    assert all(pytest_arguments(nodes, shard) == shard for shard in plan[1:])


@pytest.mark.parametrize("defect", ["missing", "duplicate", "swapped", "failure", "error"])
def test_refuses_incomplete_or_failed_shards(tmp_path: Path, defect: str) -> None:
    nodes = ["tests/test_cases.py::test_first", "tests/test_cases.py::test_second"]
    reports = [tmp_path / "first.xml", tmp_path / "second.xml"]
    write_report(reports[0], nodes[:1])
    selected = {"missing": [], "duplicate": nodes[1:] * 2, "swapped": nodes[:1]}.get(
        defect, nodes[1:]
    )
    write_report(reports[1], selected, defect if defect in ("failure", "error") else "")
    with pytest.raises(ValueError, match="Shard 2"):
        merge_reports([[nodeid] for nodeid in nodes], reports, tmp_path / "combined.xml")
    assert not (tmp_path / "combined.xml").exists()
