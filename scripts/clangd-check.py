#!/usr/bin/env python3
"""
Report clangd's diagnostics for every C++ file under the given paths: the same
diagnostics an editor shows (compiler errors/warnings, clang-tidy as configured in
.clang-tidy, include-cleaner as configured in .clangd).

clangd is driven as a language server (not `clangd --check`, which only reports
errors and skips include-cleaner).

clangd binary: $CLANGD if set, else the newest of `clangd` / `clangd-<N>` on PATH.
Ideally use the same clangd as your editor: an older one may not know newer
clang-tidy checks or recent CUDA versions and can report spurious errors.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

DEFAULT_PATHS = ["src", "pgens", "tests", "examples", "tutorials"]
EXTENSIONS = {".cpp", ".hpp", ".h"}
SEVERITY = {1: "error", 2: "warning", 3: "info", 4: "hint"}
FILE_TIMEOUT = 600.0  # seconds to wait for one file's diagnostics


# ---------------------------------------------------------------------------- #
#  clangd as a language server                                                 #
# ---------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Diag:
    path: str
    line: int
    col: int
    severity: int
    message: str
    code: str

    def __str__(self) -> str:
        sev = SEVERITY.get(self.severity, "note")
        code = f" [{self.code}]" if self.code else ""
        msg = self.message.splitlines()[0] if self.message else ""
        return f"{self.path}:{self.line}:{self.col}: {sev}: {msg}{code}"


class Clangd:
    def __init__(self, exe: str, jobs: int, root: Path) -> None:
        self.proc = subprocess.Popen(
            [exe, f"-j={jobs}", "--background-index=false", "--log=error"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.messages: "queue.Queue[Optional[dict[str, Any]]]" = queue.Queue()
        self.next_id = 0
        threading.Thread(target=self._read, daemon=True).start()
        self._request(
            "initialize",
            {
                "processId": os.getpid(),
                "rootUri": root.as_uri(),
                "capabilities": {
                    "textDocument": {"publishDiagnostics": {"versionSupport": True}}
                },
            },
        )
        self._notify("initialized", {})

    def _read(self) -> None:
        out = self.proc.stdout
        assert out is not None
        while True:
            length = None
            while True:
                header = out.readline()
                if not header:
                    self.messages.put(None)
                    return
                header = header.strip()
                if not header:
                    break
                if header.lower().startswith(b"content-length:"):
                    length = int(header.split(b":")[1])
            if length is None:
                continue
            self.messages.put(json.loads(out.read(length)))

    def _send(self, msg: dict[str, Any]) -> None:
        body = json.dumps(msg).encode()
        assert self.proc.stdin is not None
        self.proc.stdin.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
        self.proc.stdin.flush()

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def _request(self, method: str, params: dict[str, Any]) -> Any:
        self.next_id += 1
        rid = self.next_id
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        while True:
            msg = self._next(timeout=FILE_TIMEOUT)
            if msg is not None and msg.get("id") == rid and "method" not in msg:
                return msg.get("result")

    def _next(self, timeout: Optional[float]) -> Optional[dict[str, Any]]:
        """next message, answering requests from the server on the way"""
        while True:
            try:
                msg = self.messages.get(timeout=timeout)
            except queue.Empty:
                return None
            if msg is None:
                raise RuntimeError("clangd exited unexpectedly")
            if "method" in msg and "id" in msg:  # request from the server
                self._send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
                continue
            return msg

    def open(self, path: Path, version: int) -> None:
        self._notify(
            "textDocument/didOpen",
            {
                "textDocument": {
                    "uri": path.as_uri(),
                    "languageId": "cpp",
                    "version": version,
                    "text": path.read_text(errors="replace"),
                }
            },
        )

    def close(self, path: Path) -> None:
        self._notify("textDocument/didClose", {"textDocument": {"uri": path.as_uri()}})

    def next_diagnostics(self, timeout: float) -> Optional[tuple[str, Optional[int], list]]:
        """(uri, version, diagnostics) of the next publishDiagnostics, or None on timeout"""
        deadline = time.monotonic() + timeout
        while (left := deadline - time.monotonic()) > 0:
            msg = self._next(timeout=left)
            if msg is None:
                return None
            if msg.get("method") == "textDocument/publishDiagnostics":
                p = msg["params"]
                return p["uri"], p.get("version"), p["diagnostics"]
        return None

    def shutdown(self) -> None:
        try:
            self._request("shutdown", {})
            self._notify("exit", {})
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


# ---------------------------------------------------------------------------- #
#  checking files                                                              #
# ---------------------------------------------------------------------------- #
HEADER_SUFFIXES = {".h", ".hpp"}


class Checker:
    """
    Checks files[i] on demand, keeping up to `jobs` files open at once.

    Headers are checked by a separate clangd that never opens a source file: once
    clangd has parsed a .cpp including a header, it reuses that .cpp's compile command
    for the header but drops its `-x` flags, so with `-xcuda` added in .clangd the
    header is parsed as plain C++ (Kokkos then fails with "KOKKOS_ENABLE_CUDA defined
    but the compiler is not defining the __CUDACC__ macro"). Without a known includer,
    clangd infers the header's command the normal way and keeps `-xcuda`.
    """

    def __init__(self, exe: str, files: list[str], jobs: int, max_severity: int) -> None:
        self.exe = exe
        self.servers: dict[bool, Clangd] = {}  # is_header -> clangd
        self.files = files
        self.jobs = jobs
        self.max_severity = max_severity
        self.results: dict[int, list[Diag]] = {}
        self.inflight: dict[str, tuple[int, int, Clangd]] = {}  # uri -> (index, version, server)
        self.next_open = 0
        self.version = 0
        self.progress: Optional[Progress] = None

    def _fill(self) -> None:
        while len(self.inflight) < self.jobs and self.next_open < len(self.files):
            i = self.next_open
            self.next_open += 1
            if i in self.results:
                continue
            path = Path(self.files[i]).resolve()
            server = self._server(path.suffix in HEADER_SUFFIXES)
            self.version += 1
            server.open(path, self.version)
            self.inflight[path.as_uri()] = (i, self.version, server)

    def _server(self, is_header: bool) -> Clangd:
        if is_header not in self.servers:
            self.servers[is_header] = Clangd(self.exe, self.jobs, Path.cwd())
        return self.servers[is_header]

    def shutdown(self) -> None:
        for server in self.servers.values():
            server.shutdown()

    def _receive_one(self) -> None:
        if not self.inflight:
            return
        deadline = time.monotonic() + FILE_TIMEOUT
        got = None
        while got is None and time.monotonic() < deadline:
            for server in {s for _, _, s in self.inflight.values()}:
                got = server.next_diagnostics(timeout=0.05)
                if got is not None:
                    break
        if got is None:
            names = ", ".join(self.files[i] for i, _, _ in self.inflight.values())
            raise RuntimeError(f"no diagnostics from clangd after {FILE_TIMEOUT:.0f} s for: {names}")
        uri, version, raw = got
        if uri not in self.inflight:
            return  # e.g. the empty diagnostics clangd sends after didClose
        i, expected, server = self.inflight[uri]
        if version != expected:
            return  # e.g. the empty, unversioned diagnostics clangd sends on open
        del self.inflight[uri]
        server.close(Path(self.files[i]).resolve())
        diags = [
            Diag(
                path=self.files[i],
                line=d["range"]["start"]["line"] + 1,
                col=d["range"]["start"]["character"] + 1,
                severity=d.get("severity", 1),
                message=d.get("message", ""),
                code=str(d.get("code", "")),
            )
            for d in raw
            if d.get("severity", 1) <= self.max_severity
        ]
        self.results[i] = sorted(diags, key=lambda d: (d.line, d.col))
        if self.progress:
            self.progress.update(self)

    def get(self, i: int) -> list[Diag]:
        """diagnostics of files[i], checking it (and the next files) if needed"""
        if i not in self.results and self.next_open > i and not any(
            j == i for j, _, _ in self.inflight.values()
        ):
            self.next_open = i
        while i not in self.results:
            self._fill()
            self._receive_one()
        self._fill()
        return self.results[i]

    def invalidate_from(self, i: int) -> None:
        """forget results of files[i:] (after an edit), waiting for in-flight files"""
        while self.inflight:
            self._receive_one()
        for j in [j for j in self.results if j >= i]:
            del self.results[j]
        self.next_open = i
        if self.progress:
            self.progress.update(self)


class Progress:
    """single-line progress bar on stderr (only when it is a terminal)"""

    def __init__(self, total: int) -> None:
        self.total = total
        self.enabled = sys.stderr.isatty()
        self.shown = False

    def update(self, checker: Checker) -> None:
        if not self.enabled:
            return
        done = len(checker.results)
        found = sum(len(d) for d in checker.results.values())
        width = 40
        bar = "#" * (done * width // self.total)
        sys.stderr.write(
            f"\r\033[K[{bar:<{width}}] {done}/{self.total} files, {found} diagnostics"
        )
        sys.stderr.flush()
        self.shown = True

    def clear(self) -> None:
        if self.enabled and self.shown:
            sys.stderr.write("\r\033[K")
            sys.stderr.flush()
            self.shown = False


# ---------------------------------------------------------------------------- #
#  helpers                                                                     #
# ---------------------------------------------------------------------------- #
def find_clangd() -> Optional[str]:
    if env := os.environ.get("CLANGD"):
        return shutil.which(env) or (env if os.access(env, os.X_OK) else None)
    candidates = {"clangd"}
    for d in os.environ.get("PATH", "").split(os.pathsep):
        try:
            candidates |= {f for f in os.listdir(d) if re.fullmatch(r"clangd-\d+", f)}
        except OSError:
            pass
    best, best_v = None, -1
    for c in sorted(candidates):
        exe = shutil.which(c)
        if not exe:
            continue
        try:
            out = subprocess.run([exe, "--version"], capture_output=True, text=True).stdout
        except OSError:
            continue
        m = re.search(r"clangd version (\d+)", out)
        if m and int(m.group(1)) > best_v:
            best, best_v = exe, int(m.group(1))
    return best


def collect_files(paths: list[str]) -> list[str]:
    files = set()
    for p in paths:
        path = Path(p)
        if path.is_file():
            files.add(os.path.normpath(p))
        elif path.is_dir():
            for f in path.rglob("*"):
                if f.is_file() and f.suffix in EXTENSIONS:
                    files.add(os.path.normpath(str(f)))
        else:
            print(f"warning: {p} does not exist", file=sys.stderr)
    return sorted(files)  # sorted: the order of diagnostics (and so --skip) is stable


def find_compile_db(build: Optional[str]) -> Optional[Path]:
    """compile_commands.json from --build, else .clangd's CompilationDatabase, else build/"""
    candidates = []
    if build:
        candidates.append(Path(build))
    else:
        try:
            m = re.search(r"^\s*CompilationDatabase:\s*['\"]?([^'\"#\s]+)", Path(".clangd").read_text(), re.M)
            if m:
                candidates.append(Path(m.group(1)))
        except OSError:
            pass
        candidates.append(Path("build"))
    for c in candidates:
        db = c if c.name == "compile_commands.json" else c / "compile_commands.json"
        if db.is_file():
            return db
    if build:
        raise SystemExit(f"error: no compile_commands.json in {build}")
    return None


def compiled_files(db: Path) -> tuple[set[str], Optional[set[str]]]:
    """
    (sources the build compiles, headers they include) as absolute paths. Headers
    come from the compiler's dependency files (<object>.d), so they exist only once
    the project was built; None if there are none.
    """
    sources: set[str] = set()
    headers: set[str] = set()
    found_depfile = False
    for entry in json.loads(db.read_text()):
        f = Path(entry["file"])
        if not f.is_absolute():
            f = Path(entry.get("directory", ".")) / f
        sources.add(os.path.realpath(f))
        if "output" not in entry:
            continue
        depfile = db.parent / (entry["output"] + ".d")
        try:
            text = depfile.read_text(errors="replace")
        except OSError:
            continue
        found_depfile = True
        deps = text.split(":", 1)[-1].replace("\\\n", " ").split()
        headers |= {os.path.realpath(d) for d in deps if d != "\\"}
    return sources, (headers if found_depfile else None)


def read_key(prompt: str, choices: str) -> str:
    """read one key press (no Enter needed) from the terminal"""
    import termios
    import tty

    fd = sys.stdin.fileno()
    while True:
        sys.stderr.write(prompt)
        sys.stderr.flush()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            key = sys.stdin.read(1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        if key in ("", "\x04"):  # EOF / Ctrl-D
            sys.stderr.write("\n")
            return "q"
        sys.stderr.write(key + "\n")
        if key.lower() in choices:
            return key.lower()


def offer_to_save(skipped: list[Diag]) -> None:
    if not skipped:
        return
    if read_key(f"save the {len(skipped)} skipped diagnostics to a file? [y/n]: ", "yn") != "y":
        return
    default = "clangd-skipped.txt"
    try:
        name = input(f"file name [{default}]: ").strip() or default
    except EOFError:
        name = default
    Path(name).write_text("".join(f"{d}\n" for d in skipped))
    print(f"saved to {name}", file=sys.stderr)


def resume_command(args: argparse.Namespace, skip: int) -> str:
    cmd = [sys.argv[0]]
    if args.jobs != 4:
        cmd += ["-j", str(args.jobs)]
    if args.warnings:
        cmd.append("--warnings")
    if args.build:
        cmd += ["-p", args.build]
    if args.all:
        cmd.append("--all")
    cmd.append("--iterative")
    if skip:
        cmd += ["--skip", str(skip)]
    cmd += args.paths
    return " ".join(cmd)


# ---------------------------------------------------------------------------- #
#  modes                                                                       #
# ---------------------------------------------------------------------------- #
def run_all(checker: Checker, args: argparse.Namespace) -> int:
    for i in range(len(checker.files)):
        checker.get(i)
    if checker.progress:
        checker.progress.clear()
    diags = [d for i in range(len(checker.files)) for d in checker.results[i]]
    shown = diags[args.skip :]
    for d in shown:
        print(d)
    sys.stdout.flush()
    if shown:
        files = len({d.path for d in shown})
        msg = f"\n{len(shown)} diagnostics in {files} files"
        if args.skip:
            msg += f" (after ignoring the first {args.skip} of {len(diags)})"
        print(msg, file=sys.stderr)
        return 1
    if diags:
        print(f"no diagnostics after the first {args.skip} (found {len(diags)} in total)", file=sys.stderr)
    else:
        print("no diagnostics", file=sys.stderr)
    return 0


def run_iterative(checker: Checker, args: argparse.Namespace) -> int:
    interactive = sys.stdin.isatty() and sys.stderr.isatty()
    progress = checker.progress
    total = len(checker.files)
    skip = args.skip

    def skipped_so_far(upto_file: int, in_file: int) -> list[Diag]:
        out = [d for j in range(upto_file) for d in checker.results.get(j, [])]
        return out + checker.results.get(upto_file, [])[:in_file]

    i, seen = 0, 0  # current file; diagnostics in files before it (all skipped)
    while i < total:
        diags = checker.get(i)
        if seen + len(diags) <= skip:
            seen += len(diags)
            i += 1
            continue

        d = diags[skip - seen]
        if progress:
            progress.clear()
        print(d, flush=True)
        print(f"  diagnostic #{skip + 1}, file {i + 1}/{total}", file=sys.stderr)

        if not interactive:
            print(f"  fixed it?  rerun: {resume_command(args, skip)}", file=sys.stderr)
            print(f"  leave it?  skip:  {resume_command(args, skip + 1)}", file=sys.stderr)
            return 1

        key = read_key("  [c]ontinue (skip it), [r]echeck (after fixing it), [q]uit: ", "crq")
        if key == "c":
            skip += 1
        elif key == "r":
            # results from this file on may be stale (a fixed header affects later files)
            checker.invalidate_from(i)
        else:
            print(f"stopped; resume with: {resume_command(args, skip)}", file=sys.stderr)
            offer_to_save(skipped_so_far(i, skip - seen))
            return 1
        print(file=sys.stderr)
        if progress:
            progress.update(checker)

    if progress:
        progress.clear()
    if skip:
        print(f"done; no diagnostics after the {skip} skipped ones", file=sys.stderr)
        if interactive:
            offer_to_save(skipped_so_far(total, 0))
        return 1
    print("no diagnostics", file=sys.stderr)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Report clangd diagnostics (as in the editor) for C++ files.",
        epilog="paths default to: " + " ".join(DEFAULT_PATHS),
    )
    parser.add_argument("paths", nargs="*", help="files or directories to check")
    parser.add_argument("-j", "--jobs", type=int, default=4, help="files checked in parallel (default: 4)")
    parser.add_argument(
        "-w", "--warnings", action="store_true",
        help="also report warnings (and clangd's information/hint diagnostics, e.g. "
        "missing/unused includes); default: errors only",
    )
    parser.add_argument(
        "--iterative", action="store_true",
        help="go through diagnostics one at a time; at each, choose to [c]ontinue past "
        "it, [r]echeck after fixing it, or [q]uit (and optionally save the skipped ones). "
        "When not run from a terminal: print the first one and exit",
    )
    parser.add_argument("--skip", type=int, default=0, metavar="N", help="ignore the first N diagnostics")
    parser.add_argument(
        "-p", "--build", metavar="DIR",
        help="build directory with compile_commands.json (default: .clangd's "
        "CompilationDatabase, else build/); source files it does not compile are skipped "
        "(e.g. MPI-only sources in an mpi=OFF build)",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="check every source file, even those not in compile_commands.json",
    )
    args = parser.parse_args()
    if args.jobs < 1 or args.skip < 0:
        parser.error("-j must be >= 1 and --skip >= 0")
    args.paths = args.paths or []

    exe = find_clangd()
    if not exe:
        print("clangd not found (install LLVM or set CLANGD=/path/to/clangd)", file=sys.stderr)
        return 2
    version = subprocess.run([exe, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    print(f"using {version} ({exe})", file=sys.stderr)

    files = collect_files(args.paths or DEFAULT_PATHS)
    if not args.all and (db := find_compile_db(args.build)):
        sources, headers = compiled_files(db)

        def in_build(f: str) -> bool:
            if Path(f).suffix not in HEADER_SUFFIXES:
                return os.path.realpath(f) in sources
            # problem generators are always checked: a build compiles only one of them
            if headers is None or Path(f).name == "pgen.hpp":
                return True
            return os.path.realpath(f) in headers

        kept = [f for f in files if in_build(f)]
        if len(kept) < len(files):
            print(
                f"skipping {len(files) - len(kept)} files the build in {db.parent} does "
                "not compile (--all to include them)",
                file=sys.stderr,
            )
        if headers is None:
            print(
                f"note: {db.parent} has not been built, so headers it does not use "
                "(e.g. MPI-only ones in an mpi=OFF build) are still checked",
                file=sys.stderr,
            )
        files = kept
    if not files:
        print("no C++ files found", file=sys.stderr)
        return 0
    if args.skip:
        print(f"ignoring the first {args.skip} diagnostics", file=sys.stderr)

    # clangd reports e.g. missing includes as "information" and some clang-tidy
    # findings as "hint", so --warnings takes everything that is not an error too
    checker = Checker(exe, files, args.jobs, max_severity=4 if args.warnings else 1)
    checker.progress = Progress(len(files))
    checker.progress.update(checker)
    try:
        return run_iterative(checker, args) if args.iterative else run_all(checker, args)
    except KeyboardInterrupt:
        if checker.progress:
            checker.progress.clear()
        return 130
    except RuntimeError as e:
        if checker.progress:
            checker.progress.clear()
        print(f"error: {e}", file=sys.stderr)
        return 2
    finally:
        checker.shutdown()


if __name__ == "__main__":
    sys.exit(main())
