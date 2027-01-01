"""Nothing personal in the tree, and no runtime dependencies.

Home-directory paths, real emails, private IPs, pasted tokens; and the rule that the package has no runtime dependencies.
It walks the working tree rather than asking git, so it covers files not yet added. Markers
are written in pieces so that this file does not contain what it looks for.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache",
             ".mypy_cache", "dist", "build", "node_modules"}

SELF_DESCRIBING = {"tests/test_hygiene.py"}  # names the markers it searches for

PATH_MARKERS = ("/Us" + "ers/", "/ho" + "me/", "C:\\Us" + "ers", "/var/" + "folders/",
                "/priv" + "ate/tmp")

# Domains that cannot belong to a person: reserved for documentation (RFC 2606).
PLACEHOLDER_DOMAINS = ("example.com", "example.org", "example.net", "example.invalid",
                       "localhost", "users.noreply.github.com")

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)")
IPV4 = re.compile(r"(?<![\w.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?![\w.])")
TOKENS = (
    re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{32,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"xox[abprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)


def _is_personal_email(match: re.Match) -> bool:
    domain = match.group(1).lower()
    one_letter_labels = re.fullmatch(r"[a-z]\.[a-z]", domain)   # a@b.c is a placeholder
    return not (domain.endswith(PLACEHOLDER_DOMAINS) or one_letter_labels)


def tree_files() -> list[Path]:
    found = []
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if not path.is_file() or SKIP_DIRS & set(relative.parts):
            continue
        found.append(path)
    return found


def text_of(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def scan(pattern_check) -> list[str]:
    hits = []
    for path in tree_files():
        relative = path.relative_to(ROOT).as_posix()
        text = text_of(path)
        if text is None or relative in SELF_DESCRIBING:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            for problem in pattern_check(line):
                hits.append(f"{relative}:{number}: {problem}")
    return hits


def test_the_walk_finds_the_tree():
    names = {p.relative_to(ROOT).as_posix() for p in tree_files()}
    assert {"README.md", "pyproject.toml", "openai_shim/server.py"} <= names
    assert not any(n.startswith(".venv/") for n in names)


def test_no_home_directory_or_temp_paths():
    assert scan(lambda line: [m for m in PATH_MARKERS if m in line]) == []


def test_no_email_addresses_but_placeholders():
    def check(line):
        return [m.group(0) for m in EMAIL.finditer(line) if _is_personal_email(m)]

    assert scan(check) == []


def _is_public_or_private_address(match: re.Match) -> bool:
    octets = [int(g) for g in match.groups()]
    if any(o > 255 for o in octets):
        return False  # a version number, not an address
    first, second, third = octets[0], octets[1], octets[2]
    reserved = (
        first in (0, 127, 255)                               # this host, loopback, broadcast
        or (first, second, third) in {(192, 0, 2), (198, 51, 100), (203, 0, 113)}   # RFC 5737
    )
    return not reserved


def test_no_real_ip_addresses():
    def check(line):
        return [m.group(0) for m in IPV4.finditer(line) if _is_public_or_private_address(m)]

    assert scan(check) == []


def _token_hits(line: str) -> list[str]:
    # AWS's documented example key ends in EXAMPLE: it is a placeholder by name.
    return [p.pattern for p in TOKENS
            if (m := p.search(line)) and "EXAMPLE" not in m.group(0)]


def test_no_tokens_or_private_keys():
    assert scan(_token_hits) == []


def test_the_checks_catch_what_they_claim_to():
    """Negative controls: a scanner that flags nothing would pass the tests above."""
    cases = [
        ("see /Us" + "ers/someone/project", True),
        ("mail me at someone@corp.test", True),
        ("mail me at someone@example.com", False),
        ("connect to 10.1.2.3", True),
        ("connect to 127.0.0.1 or 192.0.2.20", False),
        ("version 2.1.259.1 of the thing", False),
        ("a@b.c and AKIAIOSFODNN7EXAMPLE", False),
        ("key sk-ant-" + "a" * 30, True),
    ]
    for line, flagged in cases:
        found = (
            [m for m in PATH_MARKERS if m in line]
            + [m.group(0) for m in EMAIL.finditer(line) if _is_personal_email(m)]
            + [m.group(0) for m in IPV4.finditer(line) if _is_public_or_private_address(m)]
            + _token_hits(line)
        )
        assert bool(found) is flagged, line


# ------------------------------------------------------------------------- packaging

def test_the_package_has_no_runtime_dependencies():
    import tomllib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["dependencies"] == []


def _jobs(workflow: str) -> dict[str, str]:
    """Each job's text, by name. By indentation, as the tree has no YAML parser to import."""
    text = (ROOT / ".github/workflows" / workflow).read_text().split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([\w-]+):\n", text, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def test_nothing_is_published_unless_the_tests_passed_on_the_tagged_commit():
    jobs = _jobs("release.yml")
    assert re.search(r"^    uses: \./\.github/workflows/ci\.yml$", jobs["test"], re.M)
    assert re.search(r"^    needs: \[test, build\]$", jobs["publish"], re.M)
    # A status function in `if` would let the job run after a failure.
    assert not re.search(r"always\(|failure\(|cancelled\(|continue-on-error", "".join(jobs.values()))
    assert "\n  workflow_call:" in (ROOT / ".github/workflows/ci.yml").read_text()
    assert "pytest" in _jobs("ci.yml")["test"]
    assert [name for name, job in jobs.items() if "gh-action-pypi-publish" in job] == ["publish"]


def test_the_build_tools_are_pinned_to_one_version():
    import tomllib

    requires = tomllib.loads((ROOT / "pyproject.toml").read_text())["build-system"]["requires"]
    assert requires and all(re.fullmatch(r"[\w-]+==[\d.]+", r) for r in requires), requires
    jobs = "".join("".join(_jobs(w).values()) for w in ("ci.yml", "release.yml"))
    pins = re.findall(r'^          version: "(\d+\.\d+\.\d+)"$', jobs, re.M)
    assert len(pins) == jobs.count("astral-sh/setup-uv@") and len(set(pins)) == 1, pins
