#!/usr/bin/env python3
"""Pre-commit checks for entity.

Runs five read-only checks and reports what has to change -- it never modifies a file:

  1. code formatting      clang-format (C++, against `.clang-format`) and cmake-format
                          (CMake), over the trees `dev/scripts/format.sh` formats
  2. header descriptions  every header in src/ opens with the `/** ... */` block that
                          CODEGUIDE.md describes (@file, @brief, @implements, ...)
  3. include guards       `#ifndef X` / `#define X` on top and `#endif // X` at the bottom,
                          X being the header's path under src/ in upper case, e.g.
                          src/global/utils/formatting.h -> GLOBAL_UTILS_FORMATTING_H
  4. input files          every .toml in pgens/, examples/ and tutorials/ validates against
                          `entity.schema.json` (tombi, which `.tombi.toml` points at it)
  5. reference input      `input.default.toml` is what `scripts/generate_template.py -d`
                          renders from the schema, up to formatting (indentation,
                          alignment, blank lines)

A check whose tool (clang-format, cmake-format or tombi) is not installed is skipped with
a warning.  Only the Python standard library is used.

Usage:

    python scripts/precommit.py                  # run every check
    python scripts/precommit.py --color never    # plain output (also: NO_COLOR=1)
    python scripts/precommit.py --strict         # a check that cannot run fails (CI)

The exit status is 1 if any check found a problem and 0 otherwise (a skipped check does
not fail, unless --strict), so the script also works as a git hook -- note that it checks
the working tree, not only what is staged:

    ln -s ../../scripts/precommit.py .git/hooks/pre-commit
"""

from __future__ import annotations

import argparse
import difflib
import functools
import os
import posixpath
import re
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parent.parent

# -- what is checked (paths relative to the repository root) ------------------------------

# formatting: the trees `dev/scripts/format.sh` formats, plus the root CMakeLists.txt
CPP_PATHS = ("src", "minimal", "tests", "pgens", "examples", "tutorials")
CPP_SUFFIXES = (".cpp", ".hpp", ".h")
CMAKE_PATHS = ("CMakeLists.txt", "cmake", "src", "minimal", "tests")

# header descriptions and include guards.  The problem generators (pgens/, examples/,
# tutorials/) are left out on purpose: they all share the `PROBLEM_GENERATOR_H` guard and
# carry no description block.
HEADER_PATHS = ("src",)
HEADER_SUFFIXES = (".h", ".hpp")
# `@file` is the path a header is #include-d by, i.e. relative to the first of these that
# contains it (src/global/ is an include root of its own: `#include "utils/formatting.h"`)
INCLUDE_ROOTS = ("src/global", "src")
# the guard macro is spelled from the path relative to the first of these
GUARD_ROOTS = ("src",)

# input files validated against entity.schema.json
TOML_PATHS = ("pgens", "examples", "tutorials")

# the reference input, and the command that renders it from entity.schema.json
DEFAULT_INPUT = "input.default.toml"
TEMPLATE_COMMAND = ("scripts/generate_template.py", "-d")
MAX_DIFF_LINES = 20  # differing lines shown before cutting the listing short

# description fields, in the order CODEGUIDE.md lists them -- and the order they must appear
DOC_FIELDS = ("file", "brief", "implements", "cpp", "namespaces", "macros", "note", "example")
DOC_REQUIRED = ("file", "brief")
DOC_LISTS = ("implements", "cpp", "namespaces", "macros")  # hold '  - item' entries
DOC_REPEATABLE = ("note", "example")  # free-form text, as many as needed

DOC_TEMPLATE = """\
/**
 * @file utils/formatting.h       <- the path it is #include-d by
 * @brief One line on what the file contains
 * @implements
 *   - fmt::Formatter<>            <- struct/class (template)
 *   - fmt::pad -> std::string     <- function with its return type
 *   - type fmt::str_t             <- type alias
 *   - enum fmt::Align             <- enum
 *   - macro FMT_HERE              <- macro
 * @cpp:
 *   - formatting.cpp
 * @namespaces:
 *   - fmt::
 * @macros:
 *   - MPI_ENABLED
 * @note Anything else worth knowing (repeat as needed)
 * @example fmt::pad("ab", 4) returns "ab  " (repeat as needed)
 */"""

# -- terminal output ----------------------------------------------------------------------

_COLOR = False
BOLD, DIM, RED, GREEN, YELLOW, CYAN = "1", "2", "31", "32", "33", "36"

_UNICODE = {"pass": "✓", "fail": "✗", "warn": "!", "skip": "–", "bar": "━"}
_ASCII = {"pass": "+", "fail": "x", "warn": "!", "skip": "-", "bar": "="}
G = _UNICODE


def paint(text: str, *codes: str) -> str:
    if not _COLOR or not codes:
        return text
    return f"\033[{';'.join(codes)}m{text}\033[0m"


def title(text: str) -> None:
    width = min(shutil.get_terminal_size((88, 24)).columns, 88)
    head = f"{G['bar'] * 3} {text} "
    print()
    print(paint(head, BOLD, CYAN) + paint(G["bar"] * max(3, width - len(head)), CYAN))


def info(text: str) -> None:
    print(f"  {paint(text, DIM)}")


def ok(text: str) -> None:
    print(f"  {paint(G['pass'], BOLD, GREEN)} {text}")


def bad(text: str) -> None:
    print(f"  {paint(G['fail'], BOLD, RED)} {text}")


def warn(text: str) -> None:
    print(f"  {paint(G['warn'], BOLD, YELLOW)} {paint(text, YELLOW)}")


def plural(n: int, word: str, many: Optional[str] = None) -> str:
    return f"{n} {word if n == 1 else (many or word + 's')}"


Issue = Tuple[Optional[int], str]  # (line number or None, what to change)


def report_file(path: str, issues: Sequence[Tuple[object, str]], glyph: str = "fail") -> None:
    """`issues` holds (location -- a line number, 'line:col' or None -- , message)."""
    color = RED if glyph == "fail" else YELLOW
    print(f"  {paint(G[glyph], BOLD, color)} {paint(path, BOLD)}")
    locs = [f"line {where}" if where is not None else "" for where, _ in issues]
    pad = max(map(len, locs), default=0)
    for loc, (_, text) in zip(locs, issues):
        print(f"      {paint(loc.ljust(pad) + '  ', DIM) if pad else ''}{text}")


@dataclass
class Outcome:
    status: str  # "pass", "fail" or "skip"
    summary: str = ""
    incomplete: bool = False  # passed, but part of the check was skipped


# -- helpers ------------------------------------------------------------------------------


def run(cmd: Sequence[str], stdin: Optional[bytes] = None, env: Optional[dict] = None):
    return subprocess.run(list(cmd), cwd=REPO, input=stdin, capture_output=True, env=env)


def text_of(proc: subprocess.CompletedProcess) -> str:
    return (proc.stdout + proc.stderr).decode("utf-8", "replace")


def pmap(fn: Callable, items: Sequence) -> list:
    with ThreadPoolExecutor(max_workers=min(32, os.cpu_count() or 4)) as pool:
        return list(pool.map(fn, items))


def tool_version(exe: str) -> str:
    try:
        match = re.search(r"\d+(?:\.\d+)+", text_of(run([exe, "--version"])))
    except OSError:
        return "?"
    return match.group(0) if match else "?"


_WALK_SKIP = re.compile(r"^(\..*|build.*|temp.*|extern|__pycache__)$")


def _walk(paths: Iterable[str]) -> Iterator[str]:
    """Fallback file listing for when git is unavailable."""
    for path in paths:
        root = REPO / path
        if root.is_file():
            yield path
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not _WALK_SKIP.match(d)]
            for name in filenames:
                yield (Path(dirpath) / name).relative_to(REPO).as_posix()


def repo_files(paths: Sequence[str], keep: Callable[[str], bool]) -> List[str]:
    """Files under `paths` that git does not ignore (tracked or not), filtered by `keep`."""
    present = [p for p in paths if (REPO / p).exists()]
    if not present:
        return []
    try:
        proc = run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
                    "--", *present])
        if proc.returncode != 0:
            raise OSError(proc.stderr.decode("utf-8", "replace"))
        found: Iterable[str] = (f for f in proc.stdout.decode("utf-8", "replace").split("\0") if f)
    except OSError:
        found = _walk(present)
    return sorted({f for f in found if keep(f) and (REPO / f).is_file()})


@functools.lru_cache(maxsize=None)
def read(path: str) -> str:
    return (REPO / path).read_text(encoding="utf-8", errors="replace")


def under(path: str, roots: Sequence[str]) -> str:
    """`path` relative to the first of `roots` that contains it (else unchanged)."""
    for root in roots:
        prefix = root.rstrip("/") + "/"
        if path.startswith(prefix):
            return path[len(prefix):]
    return path


def expected_guard(path: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "_", under(path, GUARD_ROOTS)).upper()


def headers() -> List[str]:
    return repo_files(HEADER_PATHS, lambda f: f.endswith(HEADER_SUFFIXES))


def where(paths: Sequence[str]) -> str:
    return ", ".join(p if "." in p else p + "/" for p in paths)


# -- 1. formatting ------------------------------------------------------------------------


def clang_format_check(files: Sequence[str]) -> Tuple[str, int]:
    """Returns (status, number of offending files)."""
    exe = shutil.which("clang-format")
    if exe is None:
        warn("clang-format not found -- skipping the C++ formatting check")
        return "skip", 0
    version = tool_version(exe)
    probe = run([exe, "--style=file", "--dump-config"])
    if probe.returncode != 0:
        warn(f"clang-format {version} cannot read .clang-format (too old?) -- skipping "
             "the C++ formatting check")
        for line in probe.stderr.decode("utf-8", "replace").splitlines()[:3]:
            info(f"    {line}")
        return "skip", 0

    info(f"clang-format {version}: {plural(len(files), 'C++ file')} in {where(CPP_PATHS)}")

    def one(path: str):
        proc = run([exe, "--style=file", "--dry-run", "--Werror", path])
        err = proc.stderr.decode("utf-8", "replace")
        return path, proc.returncode, err.count("[-Wclang-format-violations]"), err

    results = pmap(one, files)
    unformatted = [(p, n) for p, _, n, _ in results if n]
    broken = [(p, err) for p, rc, n, err in results if rc != 0 and n == 0]
    if not unformatted and not broken:
        ok("all C++ files are formatted")
        return "pass", 0
    if unformatted:
        bad(f"{plural(len(unformatted), 'C++ file')} of {len(files)} "
            f"need{'s' if len(unformatted) == 1 else ''} formatting:")
        pad = max(len(p) for p, _ in unformatted)
        for path, n in unformatted:
            spots = "(" + plural(n, "spot") + ")"
            print(f"      {path:<{pad}}  {paint(spots, DIM)}")
    for path, err in broken:
        bad(f"clang-format failed on {path}:")
        for line in err.strip().splitlines()[:3]:
            info(f"    {line}")
    return "fail", len(unformatted) + len(broken)


def cmake_format_check(files: Sequence[str]) -> Tuple[str, int]:
    exe = shutil.which("cmake-format")
    if exe is None:
        warn("cmake-format not found -- skipping the CMake formatting check")
        return "skip", 0
    info(f"cmake-format {tool_version(exe)}: {plural(len(files), 'CMake file')} "
         f"in {where(CMAKE_PATHS)}")

    def one(path: str):
        proc = run([exe, path])
        if proc.returncode != 0:
            return path, None, proc.stderr.decode("utf-8", "replace")
        return path, proc.stdout != (REPO / path).read_bytes(), ""

    results = pmap(one, files)
    unformatted = [p for p, changed, _ in results if changed]
    broken = [(p, err) for p, changed, err in results if changed is None]
    if not unformatted and not broken:
        ok("all CMake files are formatted")
        return "pass", 0
    if unformatted:
        bad(f"{plural(len(unformatted), 'CMake file')} of {len(files)} "
            f"need{'s' if len(unformatted) == 1 else ''} formatting:")
        for path in unformatted:
            print(f"      {path}")
    for path, err in broken:
        bad(f"cmake-format failed on {path}:")
        for line in err.strip().splitlines()[-3:]:
            info(f"    {line}")
    return "fail", len(unformatted) + len(broken)


def check_formatting() -> Outcome:
    cpp = repo_files(CPP_PATHS, lambda f: f.endswith(CPP_SUFFIXES))
    cmake = repo_files(CMAKE_PATHS, lambda f: f.endswith(".cmake") or
                       posixpath.basename(f) == "CMakeLists.txt")
    cpp_status, cpp_bad = clang_format_check(cpp)
    cmake_status, cmake_bad = cmake_format_check(cmake)
    statuses = {"clang-format": cpp_status, "cmake-format": cmake_status}
    skipped = [tool for tool, s in statuses.items() if s == "skip"]
    if "fail" in statuses.values():
        info("fix with `clang-format -i <file>` / `cmake-format -i <file>`, "
             "or ./dev/scripts/format.sh")
        return Outcome("fail", f"{plural(cpp_bad + cmake_bad, 'file')} to reformat")
    if len(skipped) == len(statuses):
        return Outcome("skip", "clang-format and cmake-format not available")
    checked = (len(cpp) if cpp_status == "pass" else 0) + \
              (len(cmake) if cmake_status == "pass" else 0)
    note = f" ({', '.join(skipped)} skipped)" if skipped else ""
    return Outcome("pass", f"{plural(checked, 'file')} formatted{note}", bool(skipped))


# -- 2. header descriptions ---------------------------------------------------------------

LEADING_COMMENT = re.compile(r"\A\s*/\*(\*?)(.*?)\*/", re.S)
LATER_DESCRIPTION = re.compile(r"/\*\*(?:(?!\*/).)*?@file", re.S)
FIELD_LINE = re.compile(r"@(\w+):?(?:\s+(.*))?$")
BULLET = re.compile(r"^(\s*)- (.*)$")
NAMESPACE_DECL = re.compile(r"^\s*(?:inline\s+)?namespace\s+([A-Za-z_][\w:]*)\s*\{", re.M)


@dataclass
class DocField:
    name: str
    value: str  # text on the field's own line
    line: int
    body: List[Tuple[int, str]] = field(default_factory=list)  # following lines


def parse_description(text: str, match: re.Match) -> Tuple[List[DocField], List[Issue]]:
    first = text.count("\n", 0, match.start(2)) + 1
    fields: List[DocField] = []
    stray: List[Issue] = []
    current: Optional[DocField] = None  # None before the first field and in '!' blocks
    for offset, raw in enumerate(match.group(2).split("\n")):
        lineno = first + offset
        content = re.sub(r"^\s*\*? ?", "", raw, count=1).rstrip()
        stripped = content.strip()
        tag = FIELD_LINE.match(stripped)
        if tag:
            current = DocField(tag.group(1), (tag.group(2) or "").strip(), lineno)
            fields.append(current)
        elif stripped.startswith("!"):  # '!TODO:' blocks are free-form and end a field
            current = None
        elif current is not None:
            current.body.append((lineno, content))
        elif stripped and not fields:
            stray.append((lineno, f"text before the first field: '{stripped}' -- the "
                                  "description has to start with @file"))
    return fields, stray


def cpp_exists(header: str, entry: str, cpp_files: Sequence[str]) -> bool:
    beside = posixpath.normpath(posixpath.join(posixpath.dirname(header), entry))
    if (REPO / beside).is_file():
        return True
    return any(f == entry or f.endswith("/" + entry) for f in cpp_files)


def namespace_fix(entry: str, declared: Sequence[str]) -> str:
    """Best guess at the namespace an `@namespaces` entry meant."""
    entry = entry.strip(":")
    candidates = [d for d in declared if entry == d or entry.startswith(d + "::")]
    return (max(candidates, key=len) if candidates else entry) + "::"


def list_entry_issues(header: str, fld: DocField, entries: List[Tuple[int, str]],
                      declared: Sequence[str], cpp_files: Sequence[str]) -> List[Issue]:
    issues: List[Issue] = []
    for line, entry in entries:
        if fld.name == "namespaces":
            name = re.sub(r"\s*\(.*\)$", "", entry)  # allow a trailing '(remark)'
            if not re.fullmatch(r"(?:[A-Za-z_]\w*::)+", name):
                issues.append((line, f"@namespaces entry '{entry}' should be written as "
                                     f"'{namespace_fix(name, declared)}' (namespace "
                                     "name with a trailing '::')"))
        elif fld.name == "cpp":
            if not entry.endswith(".cpp"):
                issues.append((line, f"@cpp entry '{entry}' should be a .cpp file"))
            elif not cpp_exists(header, entry, cpp_files):
                issues.append((line, f"@cpp lists '{entry}', but no such file exists -- "
                                     "fix the path or drop the entry"))
        elif fld.name == "macros":
            if not re.match(r"[A-Z_][A-Z0-9_]*\b", entry):
                issues.append((line, f"@macros entry '{entry}' should start with the "
                                     "macro's name, e.g. 'MPI_ENABLED'"))
    return issues


def description_issues(path: str, cpp_files: Sequence[str]) -> List[Issue]:
    text = read(path)
    include = under(path, INCLUDE_ROOTS)
    match = LEADING_COMMENT.match(text)
    if not match or "@" not in match.group(2):
        if LATER_DESCRIPTION.search(text):
            return [(None, "the description block has to be the very first thing in the "
                           "file -- move it above the include guard")]
        return [(None, "no description: start the file with a /** ... */ block holding at "
                       f"least '@file {include}' and '@brief <one line>'")]

    issues: List[Issue] = []
    start = text.count("\n", 0, match.start()) + 1
    if not match.group(1):
        issues.append((start, "the description opens with '/*' -- make it a '/**' comment"))
    fields, stray = parse_description(text, match)
    issues.extend(stray)
    names = [f.name for f in fields]
    allowed = ", ".join("@" + n for n in DOC_FIELDS)

    for fld in fields:
        if fld.name not in DOC_FIELDS:
            issues.append((fld.line, f"unknown field '@{fld.name}' (CODEGUIDE.md allows "
                                     f"{allowed})"))

    if "file" not in names:
        issues.append((start, f"missing '@file {include}'"))
    if "brief" not in names:
        issues.append((start, "missing '@brief <one line on what the file contains>'"))
    for fld in fields:
        if fld.name == "file":
            if fld.value != include:
                have = f"'@file {fld.value}'" if fld.value else "an empty @file"
                issues.append((fld.line, f"{have} should be '@file {include}' "
                                         "(the path it is #include-d by)"))
        elif fld.name == "brief":
            if not fld.value and not any(t.strip() for _, t in fld.body):
                issues.append((fld.line, "@brief is empty -- add a one-line description"))

    for name, count in Counter(names).items():
        if count > 1 and name in DOC_FIELDS and name not in DOC_REPEATABLE:
            issues.append((None, f"@{name} appears {count} times -- merge them into one"))

    known = [f for f in fields if f.name in DOC_FIELDS]
    for prev, cur in zip(known, known[1:]):
        if DOC_FIELDS.index(cur.name) < DOC_FIELDS.index(prev.name):
            issues.append((cur.line, f"@{cur.name} comes after @{prev.name} -- order the "
                                     f"fields as {', '.join('@' + n for n in DOC_FIELDS)}"))
            break

    declared = list(dict.fromkeys(NAMESPACE_DECL.findall(text)))
    if declared and "namespaces" not in names:
        listed = ", ".join(f"'  - {d}::'" for d in declared[:3])
        issues.append((None, f"missing '@namespaces:' -- the file declares "
                             f"{'namespaces' if len(declared) > 1 else 'namespace'} "
                             f"{', '.join(declared[:3])}{', ...' if len(declared) > 3 else ''}; "
                             f"list {'them' if len(declared) > 1 else 'it'} as {listed}"))

    for fld in fields:
        if fld.name not in DOC_LISTS:
            continue
        if fld.value:
            issues.append((fld.line, f"put the @{fld.name} entries on their own lines, "
                                     f"as '  - {fld.value}'"))
        entries: List[Tuple[int, str]] = []
        indent: Optional[int] = None
        for line, content in fld.body:
            if not content.strip():
                continue
            bullet = BULLET.match(content)
            if bullet:
                indent = len(bullet.group(1))
                entries.append((line, bullet.group(2).strip()))
            elif indent is not None and len(content) - len(content.lstrip()) > indent:
                continue  # continuation of the previous entry
            else:
                issues.append((line, f"'{content.strip()}' under @{fld.name} is not a list "
                                     f"entry -- write it as '  - {content.strip()}'"))
        if not entries and not fld.value:
            issues.append((fld.line, f"@{fld.name} has no entries -- list them as "
                                     "'  - item', or drop the field"))
        issues.extend(list_entry_issues(path, fld, entries, declared, cpp_files))

    return sorted(issues, key=lambda issue: (issue[0] or 0))


def check_descriptions() -> Outcome:
    files = headers()
    cpp_files = repo_files(("src",), lambda f: f.endswith(".cpp"))
    info(f"{plural(len(files), 'header')} in {where(HEADER_PATHS)}, against the description "
         "format in CODEGUIDE.md")
    failing = [(path, issues) for path in files
               for issues in [description_issues(path, cpp_files)] if issues]
    for path, issues in failing:
        report_file(path, issues)
    if not failing:
        ok(f"all {plural(len(files), 'header')} have a proper description")
        return Outcome("pass", f"{plural(len(files), 'header')} checked")
    bad(f"{len(failing)} of {plural(len(files), 'header')} need changes to the description")
    info("expected format:")
    for line in DOC_TEMPLATE.splitlines():
        info(f"    {line}")
    return Outcome("fail", f"{len(failing)} of {plural(len(files), 'header')} to fix")


# -- 3. include guards --------------------------------------------------------------------


def leading_code(lines: Sequence[str], count: int) -> List[Tuple[int, str]]:
    """The first `count` lines holding code (comments and blank lines skipped)."""
    found: List[Tuple[int, str]] = []
    in_comment = False
    for index, raw in enumerate(lines):
        rest = raw.strip()
        while rest:
            if in_comment:
                end = rest.find("*/")
                rest = "" if end < 0 else rest[end + 2:].strip()
                in_comment = end < 0
            elif rest.startswith("/*"):
                in_comment, rest = True, rest[2:]
            elif rest.startswith("//"):
                rest = ""
            else:
                break
        if rest:
            found.append((index + 1, rest))
            if len(found) == count:
                break
    return found


def guard_issues(path: str) -> List[Issue]:
    text = read(path)
    lines = text.splitlines()
    guard = expected_guard(path)
    issues: List[Issue] = []

    for index, line in enumerate(lines):
        if re.match(r"\s*#\s*pragma\s+once\b", line):
            issues.append((index + 1, "replace '#pragma once' with an #ifndef/#define/#endif "
                                      f"guard named {guard}"))

    top = leading_code(lines, 2)
    ifndef = re.fullmatch(r"#\s*ifndef\s+(\w+)\s*(?://.*)?", top[0][1]) if top else None
    if ifndef is None:
        line = top[0][0] if top else 1
        issues.append((line, f"no include guard on top -- the first code after the "
                             f"description must be '#ifndef {guard}' and '#define {guard}'"))
    else:
        line, name = top[0][0], ifndef.group(1)
        if name != guard:
            issues.append((line, f"'#ifndef {name}' should be '#ifndef {guard}'"))
        define = (re.fullmatch(r"#\s*define\s+(\w+)\s*(?://.*)?", top[1][1])
                  if len(top) > 1 else None)
        if define is None:
            issues.append((line, f"'#ifndef {name}' must be followed directly by "
                                 f"'#define {guard}'"))
        elif define.group(1) != guard:
            issues.append((top[1][0], f"'#define {define.group(1)}' should be "
                                      f"'#define {guard}'"))

    filled = [(index + 1, line.strip()) for index, line in enumerate(lines) if line.strip()]
    line, last = filled[-1] if filled else (1, "")
    endif = re.fullmatch(r"#\s*endif\b\s*(.*)", last)
    if endif is None:
        issues.append((line, f"the file must end with '#endif // {guard}' "
                             f"(it ends with '{last[:40]}')"))
    elif not endif.group(1):
        issues.append((line, f"'#endif' should name its guard: '#endif // {guard}'"))
    else:
        comment = re.fullmatch(r"//\s*(\w+)", endif.group(1))
        if comment is None or comment.group(1) != guard:
            issues.append((line, f"'{last}' should be '#endif // {guard}'"))
    return sorted(issues, key=lambda issue: issue[0] or 0)


def check_guards() -> Outcome:
    files = headers()
    info(f"{plural(len(files), 'header')} in {where(HEADER_PATHS)}: the guard is the path "
         f"under {where(GUARD_ROOTS)} in upper case, e.g. GLOBAL_UTILS_FORMATTING_H")
    failing = [(path, issues) for path in files for issues in [guard_issues(path)] if issues]
    for path, issues in failing:
        report_file(path, issues)
    if not failing:
        ok(f"all {plural(len(files), 'header')} have proper include guards")
        return Outcome("pass", f"{plural(len(files), 'header')} checked")
    bad(f"{len(failing)} of {plural(len(files), 'header')} need changes to the include guard")
    return Outcome("fail", f"{len(failing)} of {plural(len(files), 'header')} to fix")


# -- 4. input files vs schema -------------------------------------------------------------

TOMBI_DIAG = re.compile(r"^\s*(Error|Warning):\s*(.*?)\s*$")
TOMBI_AT = re.compile(r"^\s*at\s+(.+?):(\d+):(\d+)\s*$")
PROBE_KEY = "__precommit_probe__"


def tombi_diagnostics(output: str) -> List[Tuple[str, str, str]]:
    """(level, position, message) for each diagnostic tombi printed."""
    diags: List[Tuple[str, str, str]] = []
    for line in output.splitlines():
        diag = TOMBI_DIAG.match(line)
        at = TOMBI_AT.match(line)
        if diag:
            diags.append((diag.group(1).lower(), "", diag.group(2)))
        elif at and diags and not diags[-1][1]:
            level, _, message = diags[-1]
            diags[-1] = (level, f"{at.group(2)}:{at.group(3)}", message)
    return diags


def check_inputs() -> Outcome:
    exe = shutil.which("tombi")
    if exe is None:
        warn("tombi not found -- skipping the schema check "
             "(install it with `uvx tombi`, `pip install tombi` or `npm i -g tombi`)")
        return Outcome("skip", "tombi not available")
    files = repo_files(TOML_PATHS, lambda f: f.endswith(".toml"))
    env = {**os.environ, "NO_COLOR": "1", "TOMBI_OFFLINE": "true"}

    # make sure the schema is actually applied: an unknown key has to be rejected
    probe = run([exe, "lint", "-", "--stdin-filename", f"{TOML_PATHS[0]}/{PROBE_KEY}.toml"],
                stdin=f"[simulation]\n  {PROBE_KEY} = 1\n".encode(), env=env)
    if probe.returncode == 0 or PROBE_KEY not in text_of(probe):
        warn("tombi does not apply entity.schema.json to the input files (the association "
             "lives in .tombi.toml) -- skipping the schema check")
        for line in text_of(probe).strip().splitlines()[:3]:
            info(f"    {line}")
        return Outcome("skip", "tombi does not apply the schema")

    info(f"tombi {tool_version(exe)}: {plural(len(files), 'input file')} in "
         f"{where(TOML_PATHS)}, against entity.schema.json")

    def one(path: str):
        proc = run([exe, "lint", path], env=env)
        return path, proc.returncode, text_of(proc)

    failing, warnings = 0, 0
    for path, code, output in pmap(one, files):
        diags = tombi_diagnostics(output)
        if code == 0 and not diags:
            continue
        failing += code != 0
        warnings += sum(level == "warning" for level, _, _ in diags)
        issues: List[Tuple[object, str]] = []
        for level, position, message in diags:
            label = paint(f"{level:<9}", RED if level == "error" else YELLOW)
            issues.append((position or None, f"{label}{message}"))
        if code != 0 and not diags:  # something tombi reported in a form we do not parse
            issues = [(None, line) for line in output.strip().splitlines()[:5]]
        report_file(path, issues, "fail" if code != 0 else "warn")

    extra = f" ({plural(warnings, 'warning')})" if warnings else ""
    if failing:
        bad(f"{failing} of {plural(len(files), 'input file')} do not validate against "
            f"entity.schema.json{extra}")
        return Outcome("fail", f"{failing} of {plural(len(files), 'file')} invalid{extra}")
    ok(f"all {plural(len(files), 'input file')} validate against entity.schema.json{extra}")
    return Outcome("pass", f"{plural(len(files), 'file')} valid{extra}")


# -- 5. reference input vs its generator --------------------------------------------------


def significant_lines(text: str) -> List[Tuple[int, str, str]]:
    """(line number, line, line with whitespace collapsed) for every non-blank line.

    Comparing the collapsed lines ignores what formatting changes -- indentation, the
    alignment of `=` and of trailing comments, blank lines -- so the generator's raw
    output and its `tombi format`-ted version compare equal."""
    return [(number, line.rstrip(), " ".join(line.split()))
            for number, line in enumerate(text.splitlines(), start=1) if line.strip()]


def check_default_input() -> Outcome:
    command = " ".join(("python",) + TEMPLATE_COMMAND)
    regenerate = f"{command} -o {DEFAULT_INPUT}"
    if not (REPO / TEMPLATE_COMMAND[0]).is_file():
        warn(f"{TEMPLATE_COMMAND[0]} not found -- skipping the reference input check")
        return Outcome("skip", f"{TEMPLATE_COMMAND[0]} not found")
    info(f"{DEFAULT_INPUT} vs the output of `{command}`, ignoring formatting")

    proc = run([sys.executable, *TEMPLATE_COMMAND])
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        if any("ModuleNotFoundError" in line for line in err):  # e.g. tomllib, Python < 3.11
            warn(f"{TEMPLATE_COMMAND[0]} cannot run with this Python "
                 f"({sys.version.split()[0]}) -- skipping the reference input check")
            info(f"    {err[-1]}")
            return Outcome("skip", "generator cannot run")
        bad(f"{TEMPLATE_COMMAND[0]} failed (exit {proc.returncode}):")
        for line in err[-5:]:
            info(f"    {line}")
        return Outcome("fail", "generator failed")
    if not (REPO / DEFAULT_INPUT).is_file():
        bad(f"{DEFAULT_INPUT} is missing -- create it with `{regenerate}`")
        return Outcome("fail", f"{DEFAULT_INPUT} missing")

    have = significant_lines(read(DEFAULT_INPUT))
    want = significant_lines(proc.stdout.decode("utf-8", "replace"))
    matcher = difflib.SequenceMatcher(None, [key for _, _, key in have],
                                      [key for _, _, key in want], autojunk=False)
    hunks = [op for op in matcher.get_opcodes() if op[0] != "equal"]
    if not hunks:
        ok(f"{DEFAULT_INPUT} is up to date with entity.schema.json")
        return Outcome("pass", "up to date")

    # the differing lines, located by their line in DEFAULT_INPUT ('-': only in the file,
    # '+': only in the generator's output)
    issues: List[Tuple[object, str]] = []
    for _, i1, i2, j1, j2 in hunks:
        at = have[i1][0] if i1 < len(have) else (have[-1][0] + 1 if have else 1)
        lines = [paint(f"- {line}", RED) for _, line, _ in have[i1:i2]] + \
                [paint(f"+ {line}", GREEN) for _, line, _ in want[j1:j2]]
        issues.extend((at if index == 0 else None, line) for index, line in enumerate(lines))
    if len(issues) > MAX_DIFF_LINES:
        hidden = len(issues) - MAX_DIFF_LINES
        issues = issues[:MAX_DIFF_LINES] + [(None, paint(f"... {plural(hidden, 'more line')}",
                                                         DIM))]
    info(f"'-' only in {DEFAULT_INPUT}, '+' only in the generated output")
    report_file(DEFAULT_INPUT, issues)
    bad(f"{DEFAULT_INPUT} is out of date with entity.schema.json "
        f"({plural(len(hunks), 'place')} differ{'s' if len(hunks) == 1 else ''})")
    info(f"regenerate it with `{regenerate}`")
    return Outcome("fail", f"out of date ({plural(len(hunks), 'place')})")


# -- main ---------------------------------------------------------------------------------

STAGES = (
    ("Code formatting (clang-format, cmake-format)", check_formatting),
    ("Header descriptions (CODEGUIDE.md)", check_descriptions),
    ("Header include guards", check_guards),
    ("Input files vs entity.schema.json (tombi)", check_inputs),
    (f"{DEFAULT_INPUT} vs {posixpath.basename(TEMPLATE_COMMAND[0])}", check_default_input),
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    global _COLOR, G
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").split("\n\n")[0],
        epilog="Checks formatting, header descriptions, include guards, input files and "
               "the reference input; never modifies anything.  Exits with 1 if a check "
               "fails.",
    )
    parser.add_argument("--color", choices=("auto", "always", "never"), default="auto",
                        help="colored output (default: auto -- on for a terminal, off "
                             "with NO_COLOR set)")
    parser.add_argument("--strict", action="store_true",
                        help="count a check that could not run (missing tool) as a "
                             "failure, e.g. in CI")
    args = parser.parse_args(argv)

    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")
    _COLOR = args.color == "always" or (
        args.color == "auto" and sys.stdout.isatty() and not os.environ.get("NO_COLOR"))
    try:
        "".join(_UNICODE.values()).encode(sys.stdout.encoding or "ascii")
    except (UnicodeEncodeError, LookupError):
        G = _ASCII

    print(paint("entity pre-commit checks", BOLD) + paint(f"  ({REPO})", DIM))
    outcomes: List[Tuple[str, Outcome]] = []
    for index, (name, stage) in enumerate(STAGES, start=1):
        title(f"[{index}/{len(STAGES)}] {name}")
        sys.stdout.flush()
        outcomes.append((name, stage()))

    title("Summary")
    glyphs = {"pass": (G["pass"], GREEN), "fail": (G["fail"], RED), "skip": (G["warn"], YELLOW)}
    pad = max(len(name) for name, _ in outcomes)
    failed = skipped = 0
    for name, outcome in outcomes:
        not_run = outcome.status == "skip" or outcome.incomplete
        status = "fail" if outcome.status == "fail" or (args.strict and not_run) else \
                 outcome.status
        failed += status == "fail"
        skipped += not_run
        glyph, color = glyphs[status]
        print(f"  {paint(glyph, BOLD, color)} {name:<{pad}}  {paint(outcome.summary, DIM)}")

    note = ""
    if skipped:
        note = f" ({plural(skipped, 'check')} not fully run"
        note += ", which --strict counts as failed)" if args.strict else ")"
    print()
    if failed:
        print(paint(f"{G['fail']} {failed} of {plural(len(outcomes), 'check')} failed{note}",
                    BOLD, RED))
        return 1
    print(paint(f"{G['pass']} all checks passed{note}", BOLD, GREEN))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print()
        sys.exit(130)
    except BrokenPipeError:  # output piped into e.g. `head`, which exited early
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)
