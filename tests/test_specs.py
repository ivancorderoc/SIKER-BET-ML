"""Every requirement in specs/ is either named by a test or marked (untested)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ID = re.compile(r"\*\*([A-Z]+-\d+)\*\*")


def test_every_spec_requirement_has_a_test_or_says_it_has_none():
    tests = "".join(p.read_text() for p in (ROOT / "tests").glob("test_*.py") if p.name != "test_specs.py")
    missing = []
    for spec in (ROOT / "specs").glob("*.md"):
        for line in spec.read_text().splitlines():
            for rid in ID.findall(line):
                if "(untested" not in line and "(manual setting)" not in line and not re.search(rf"\b{rid}\b", tests):
                    missing.append(f"{spec.name}: {rid}")
    assert not missing, "requirements with no test: " + ", ".join(missing)


def test_ids_are_unique():
    seen = {}
    for spec in (ROOT / "specs").glob("*.md"):
        for rid in ID.findall(spec.read_text()):
            assert rid not in seen, f"{rid} defined in {seen[rid]} and {spec.name}"
            seen[rid] = spec.name
