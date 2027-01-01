"""Plan duration-balanced pytest shards and verify their combined results."""

from __future__ import annotations

import argparse
import heapq
import json
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree


def junit_key(nodeid: str) -> tuple[str, str]:
    path, address = nodeid.split("::", 1)
    name, opening, parameters = address.partition("[")
    owner, _, leaf = name.rpartition("::")
    module = path.removesuffix(".py").replace("/", ".")
    classname = f"{module}.{owner.replace('::', '.')}" if owner else module
    return classname, leaf + opening + parameters


def report_cases(report: Path) -> list[ElementTree.Element]:
    return list(ElementTree.parse(report).iter("testcase"))


def case_key(case: ElementTree.Element) -> tuple[str, str]:
    return case.attrib["classname"], case.attrib["name"]


def balanced_shards(
    nodeids: list[str], timings: dict[tuple[str, str], float], count: int
) -> list[list[str]]:
    if count < 1 or len(nodeids) < count:
        raise ValueError("Each shard must run at least one test")
    keys = {nodeid: junit_key(nodeid) for nodeid in nodeids}
    if len(set(keys.values())) != len(nodeids):
        raise ValueError("Collected tests must have unique JUnit identities")
    weights = {nodeid: max(0.001, timings.get(key, 0.05)) for nodeid, key in keys.items()}
    by_file: dict[str, list[str]] = {}
    for nodeid in nodeids:
        by_file.setdefault(nodeid.split("::", 1)[0], []).append(nodeid)
    target = sum(weights.values()) / count
    groups: list[tuple[float, list[str]]] = []
    for members in by_file.values():
        total = sum(weights[nodeid] for nodeid in members)
        if total > target:
            groups.extend((weights[nodeid], [nodeid]) for nodeid in members)
        else:
            groups.append((total, members))
    if len(groups) < count:
        groups = [(weights[nodeid], [nodeid]) for nodeid in nodeids]

    loads = [(0.0, index) for index in range(count)]
    assignment: dict[str, int] = {}
    for total, members in sorted(groups, key=lambda group: (-group[0], group[1][0])):
        weight, index = heapq.heappop(loads)
        assignment.update(dict.fromkeys(members, index))
        heapq.heappush(loads, (weight + total, index))
    shards: list[list[str]] = [[] for _ in range(count)]
    for nodeid in nodeids:
        shards[assignment[nodeid]].append(nodeid)
    return shards


def pytest_arguments(nodeids: list[str], shard: list[str]) -> list[str]:
    totals = Counter(nodeid.split("::", 1)[0] for nodeid in nodeids)
    selected = Counter(nodeid.split("::", 1)[0] for nodeid in shard)
    arguments = []
    for nodeid in shard:
        path = nodeid.split("::", 1)[0]
        arguments.append(path if selected[path] == totals[path] else nodeid)
    return list(dict.fromkeys(arguments))


def merge_reports(plan: list[list[str]], reports: list[Path], output: Path) -> None:
    if not plan or len(plan) != len(reports) or any(not shard for shard in plan):
        raise ValueError("Expected one report per nonempty shard")
    keys = [junit_key(nodeid) for shard in plan for nodeid in shard]
    if len(set(keys)) != len(keys):
        raise ValueError("Shard plan has duplicate JUnit identities")
    cases: list[ElementTree.Element] = []
    for index, (nodeids, report) in enumerate(zip(plan, reports, strict=True), start=1):
        rows = report_cases(report)
        expected = Counter(junit_key(nodeid) for nodeid in nodeids)
        observed = Counter(case_key(row) for row in rows)
        if observed != expected:
            missing = list((expected - observed).elements())[:5]
            extra = list((observed - expected).elements())[:5]
            raise ValueError(f"Shard {index}: missing {missing}; unexpected {extra}")
        if any(row.find("failure") is not None or row.find("error") is not None for row in rows):
            raise ValueError(f"Shard {index} contains a failed test")
        cases.extend(rows)
    root = ElementTree.Element("testsuites")
    suite = ElementTree.SubElement(
        root,
        "testsuite",
        name="pytest",
        tests=str(len(cases)),
        failures="0",
        errors="0",
        skipped=str(sum(row.find("skipped") is not None for row in cases)),
        time=f"{sum(float(row.attrib['time']) for row in cases):.3f}",
    )
    suite.extend(cases)
    ElementTree.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)


def collect_tests() -> list[str]:
    import pytest

    class Collector:
        nodeids: list[str]

        def pytest_collection_finish(self, session: pytest.Session) -> None:
            self.nodeids = [item.nodeid for item in session.items]

    collector = Collector()
    if pytest.main(["--collect-only", "-qq"], plugins=[collector]) != pytest.ExitCode.OK:
        raise SystemExit("Could not collect the complete pytest suite")
    return collector.nodeids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--count", type=int, required=True)
    plan.add_argument("--timings", type=Path)
    plan.add_argument("output", type=Path)
    merge = commands.add_parser("merge")
    merge.add_argument("plan", type=Path)
    merge.add_argument("output", type=Path)
    merge.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()

    if args.command == "plan":
        timings = {}
        if args.timings and args.timings.is_file():
            timings = {
                case_key(row): float(row.attrib["time"]) for row in report_cases(args.timings)
            }
        nodeids = collect_tests()
        shards = balanced_shards(nodeids, timings, args.count)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "plan.json").write_text(json.dumps(shards), encoding="utf-8")
        for index, shard in enumerate(shards, start=1):
            (args.output / f"shard-{index}.txt").write_text(
                "\n".join(pytest_arguments(nodeids, shard)) + "\n", encoding="utf-8"
            )
            print(f"Shard {index}: {len(shard)} tests")
    else:
        merge_reports(json.loads(args.plan.read_text(encoding="utf-8")), args.reports, args.output)


if __name__ == "__main__":
    main()
