#!/usr/bin/env python3
"""
entity dependency manager
=========================

A lightweight, curses-based package manager for entity's third-party
dependencies (Kokkos and ADIOS2). Packages are built from source into a prefix
(default: ~/.entity) and tracked in <prefix>/packages.json.

  add library    kokkos/adios2 -> version -> modules to load -> build options
  apply preset   queue a cluster-specific kokkos + adios2 pair
  install        generate build scripts for the queue and (optionally) run them
  uninstall      remove an installed package together with its modulefile

Menus open as columns to the right (miller-column style); the highlighted
entry is previewed in the next column.

usage:
  python3 scripts/dependencies.py [--prefix DIR] [--list]
"""

from __future__ import annotations

import argparse
import curses
import json
import locale
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, fields
from typing import Callable, Optional

# ---------------------------------------------------------------------------
# appearance
# ---------------------------------------------------------------------------

# foreground colors (use curses.COLOR_* or -1 for default)
COLOR_TITLE_FG = curses.COLOR_BLUE
COLOR_TEXT_FG = -1
COLOR_SELECTED_FG = -1
COLOR_HINT_FG = curses.COLOR_YELLOW
COLOR_OK_FG = curses.COLOR_GREEN
COLOR_ERR_FG = curses.COLOR_RED
COLOR_KEY_FG = curses.COLOR_MAGENTA
COLOR_DIM_FG = curses.COLOR_CYAN

# pair IDs (must be unique small ints)
PAIR_TITLE = 1
PAIR_TEXT = 2
PAIR_SELECTED = 3
PAIR_HINT = 4
PAIR_OK = 5
PAIR_ERR = 6
PAIR_KEY = 7
PAIR_DIM = 8

# ---------------------------------------------------------------------------
# libraries, options & presets
# ---------------------------------------------------------------------------

DEFAULT_PREFIX = os.path.join(os.path.expanduser("~"), ".entity")
TRACKER_FILE = "packages.json"
MARKER_FILE = ".entity-package.json"

LIBRARIES = {
    "kokkos": {
        "description": "performance-portability layer (required)",
        "default_version": "5.3.0",
        "repo": "https://github.com/kokkos/kokkos.git",
        "tag_prefix": "",
    },
    "adios2": {
        "description": "parallel I/O library (output & checkpoints)",
        "default_version": "2.12.1",
        "repo": "https://github.com/ornladios/ADIOS2.git",
        "tag_prefix": "v",
    },
}

KOKKOS_BACKENDS = ["cpu", "cuda", "hip", "sycl"]
KOKKOS_ARCHS = {
    "cpu": [
        "NATIVE",
        "ZEN2",
        "ZEN3",
        "ZEN4",
        "SKX",
        "ICX",
        "SPR",
        "ARMV81",
        "ARMV9_GRACE",
        "A64FX",
    ],
    "cuda": [
        "AMPERE80",
        "AMPERE86",
        "ADA89",
        "HOPPER90",
        "BLACKWELL100",
        "BLACKWELL120",
        "VOLTA70",
    ],
    "hip": ["AMD_GFX90A", "AMD_GFX942", "AMD_GFX942_APU", "AMD_GFX1100", "AMD_GFX1030"],
    "sycl": ["INTEL_PVC", "INTEL_XEHP", "INTEL_GEN"],
}
ADIOS2_MPI_MODES = ["mpi", "non-mpi"]
CXX_STANDARDS = [0, 17, 20, 23]  # 0 = auto

# each preset queues one kokkos and one adios2 package
PRESETS: dict[str, dict] = {
    "rusty": {
        "modules": ["openmpi/cuda-4.1.8", "cuda/12.8.0.lua", "gcc/14.2.0.lua"],
        "kokkos": {"backend": "cuda", "arch": "AMPERE80"},
        "adios2": {"mpi": "mpi"},
    },
    "stellar": {},
    "perlmutter": {
        "modules": ["gpu/1.0", "python/3.14-26.8.1"],
        "kokkos": {
            "backend": "cuda",
            "arch": "AMPERE80",
            "extra_flags": [
                "Kokkos_ENABLE_IMPL_CUDA_MALLOC_ASYNC=OFF",
                "CMAKE_CXX_COMPILER=CC",
            ],
        },
        "adios2": {
            "extra_flags": [
                "LIBFABRIC_ROOT=/opt/cray/libfabric/1.15.2.0/",
                "MPI_ROOT=/opt/cray/pe/craype/2.7.30",
            ],
        },
    },
    "lumi": {
        "modules": ["PrgEnv-cray", "cray-mpich", "craype-accel-amd-gfx90a", "rocm"],
        "kokkos": {
            "backend": "hip",
            "arch": "AMD_GFX90A",
            "extra_flags": ["CMAKE_CXX_COMPILER=hipcc", "AMDGPU_TARGETS=gfx90a"],
        },
        "adios2": {"extra_flags": ["CMAKE_CXX_COMPILER=CC", "CMAKE_C_COMPILER=cc"]},
    },
    "frontier": {},
    "aurora": {},
}

STATUS_GLYPH = {"installed": "✓", "pending": "…", "failed": "✗", "missing": "?"}
STATUS_PAIR = {
    "installed": PAIR_OK,
    "pending": PAIR_HINT,
    "failed": PAIR_ERR,
    "missing": PAIR_ERR,
}
STATUS_HINT = {
    "installed": "installed · → details · d uninstalls",
    "pending": "build script written but not run yet · → to build now",
    "failed": "last build failed · → to retry or view the log path",
    "missing": "tracked, but its install directory is gone · d removes the entry",
}

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def tilde(path: str) -> str:
    home = os.path.expanduser("~")
    if path == home or path.startswith(home + os.sep):
        return "~" + path[len(home) :]
    return path


def version_key(v: str) -> tuple:
    if not re.match(r"\d", v):
        return (-1,)
    return tuple(int(x) for x in re.findall(r"\d+", v))


def cycle(current, options: list):
    if current not in options:
        return options[0]
    return options[(options.index(current) + 1) % len(options)]


def ltrunc(s: str, n: int) -> str:
    if n <= 0:
        return ""
    return s if len(s) <= n else "…" + s[-(n - 1) :]


def rtrunc(s: str, n: int) -> str:
    if n <= 0:
        return ""
    return s if len(s) <= n else s[: n - 1] + "…"


def listdirs(path: str) -> list[str]:
    try:
        return sorted(
            d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))
        )
    except OSError:
        return []


# ---------------------------------------------------------------------------
# packages
# ---------------------------------------------------------------------------


@dataclass
class Package:
    name: str
    version: str
    modules: list = field(default_factory=list)
    backend: str = "cpu"  # kokkos only
    arch: str = "NATIVE"  # kokkos only
    mpi: str = "mpi"  # adios2 only
    cxx_standard: int = 0  # 0 = auto
    extra_flags: list = field(default_factory=list)
    status: str = "queued"  # queued | pending | installed | failed | missing
    build_id: str = ""
    installed_at: str = ""
    origin: str = ""

    @staticmethod
    def from_dict(d: dict) -> "Package":
        known = {f.name for f in fields(Package)}
        return Package(**{k: v for k, v in d.items() if k in known})

    def to_dict(self) -> dict:
        return asdict(self)

    def copy(self, **kw) -> "Package":
        d = self.to_dict()
        d.update(kw)
        return Package.from_dict(d)

    @property
    def variant(self) -> list[str]:
        v = self.version.replace("/", "-")
        if self.name == "kokkos":
            return [v, self.backend, self.arch.lower()]
        return [v, self.mpi]

    @property
    def key(self) -> str:
        """unique id; also the module name (e.g. kokkos/5.3.0/cuda/ampere80)"""
        return "/".join([self.name] + self.variant)

    @property
    def slug(self) -> str:
        return self.key.replace("/", "-")

    @property
    def git_ref(self) -> str:
        # numeric versions map to release tags, anything else is used verbatim
        if re.match(r"\d", self.version):
            return LIBRARIES[self.name]["tag_prefix"] + self.version
        return self.version

    def options_summary(self) -> str:
        if self.name == "kokkos":
            return f"{self.backend} · {self.arch}"
        return self.mpi

    def cxx_std(self) -> int:
        if self.cxx_standard:
            return self.cxx_standard
        if self.name == "kokkos":
            m = re.match(r"\d+", self.version)
            return 17 if (m and int(m.group()) < 5) else 20
        return 20


def install_path(prefix: str, p: Package) -> str:
    return os.path.join(prefix, *p.key.split("/"))


def modulefile_path(prefix: str, p: Package) -> str:
    return os.path.join(prefix, "modules", *p.key.split("/"))


def source_path(prefix: str, p: Package) -> str:
    return os.path.join(prefix, "src", p.slug)


def script_path(prefix: str, p: Package) -> str:
    return os.path.join(prefix, "scripts", p.slug + ".sh")


def log_path(prefix: str, p: Package) -> str:
    return os.path.join(prefix, "logs", p.slug + ".log")


def cmake_flags(prefix: str, p: Package) -> list[str]:
    flags = [
        f"CMAKE_CXX_STANDARD={p.cxx_std()}",
        "CMAKE_CXX_EXTENSIONS=OFF",
        "CMAKE_POSITION_INDEPENDENT_CODE=TRUE",
    ]
    if p.name == "kokkos":
        flags.append(f"Kokkos_ARCH_{p.arch.upper()}=ON")
        if p.backend != "cpu":
            flags.append(f"Kokkos_ENABLE_{p.backend.upper()}=ON")
    else:
        flags += [
            "BUILD_SHARED_LIBS=ON",
            "ADIOS2_USE_Python=OFF",
            "ADIOS2_USE_Fortran=OFF",
            "ADIOS2_USE_ZeroMQ=OFF",
            "BUILD_TESTING=OFF",
            "ADIOS2_BUILD_EXAMPLES=OFF",
            "ADIOS2_USE_HDF5=OFF",
            f"ADIOS2_USE_MPI={'ON' if p.mpi == 'mpi' else 'OFF'}",
            # the adios2-config shell script (for non-cmake users) is generated by
            # reconfiguring a dummy project with the bare MPI wrappers, which fails
            # when they wrap a different compiler than the loaded one; entity uses
            # find_package(adios2), so skip it
            "ADIOS2_INSTALL_GENERATE_CONFIG=OFF",
        ]
    flags.append(f"CMAKE_INSTALL_PREFIX={install_path(prefix, p)}")
    return flags + list(p.extra_flags)


def modulefile_text(prefix: str, p: Package) -> str:
    loads = "\n".join(f"module load {m}" for m in p.modules)
    base = install_path(prefix, p)
    if p.name == "kokkos":
        what = f"Kokkos {p.version} @ {p.backend} @ {p.arch}"
        env = f"setenv             Kokkos_DIR   $basedir\n\nsetenv Kokkos_ARCH_{p.arch.upper()} ON"
        if p.backend != "cpu":
            env += f"\nsetenv Kokkos_ENABLE_{p.backend.upper()} ON"
        conflict = "kokkos"
    else:
        what = f"ADIOS2 {p.version} @ {p.mpi}"
        env = (
            "setenv             ADIOS2_DIR   $basedir\n\n"
            f"setenv ADIOS2_USE_MPI {'ON' if p.mpi == 'mpi' else 'OFF'}"
        )
        conflict = "adios2"
    return f"""#%Module1.0######################################################################
##
## {what} modulefile
## generated by entity's dependency manager (scripts/dependencies.py)
##
#################################################################################
proc ModulesHelp {{ }} {{
    puts stderr "\\t{what}\\n"
}}

module-whatis      "Sets up {what}"

conflict           {conflict}
{loads}

set                basedir      {base}
prepend-path       PATH         $basedir/bin
{env}
"""


def build_script(
    prefix: str, p: Package, write_modulefile: bool, keep_source: bool
) -> str:
    q = shlex.quote
    lib = LIBRARIES[p.name]
    flags = cmake_flags(prefix, p)
    lines = [
        "#!/usr/bin/env bash",
        f"# build script for {p.key}",
        "# generated by entity's dependency manager; safe to read, edit and re-run",
        "set -eo pipefail",
        "",
    ]
    if p.modules:
        # shell functions are not inherited by this (non-interactive) bash, so
        # `module` usually has to be re-created here: preferably straight from
        # the command the parent shell uses (exported by Environment Modules /
        # Lmod), otherwise from the usual system init files
        lines += [
            "if ! type module >/dev/null 2>&1; then",
            '  if [ -n "${MODULES_CMD:-}" ] && [ -f "$MODULES_CMD" ]; then',
            '    module() { eval "$(tclsh "$MODULES_CMD" bash "$@")"; }',
            '  elif [ -n "${LMOD_CMD:-}" ] && [ -x "$LMOD_CMD" ]; then',
            '    module() { eval "$("$LMOD_CMD" bash "$@")"; }',
            "  else",
            "    for init in \\",
            '      "${MODULESHOME:+$MODULESHOME/init/bash}" \\',
            '      "${LMOD_PKG:+$LMOD_PKG/init/bash}" \\',
            "      /etc/profile.d/modules.sh /etc/profile.d/lmod.sh \\",
            "      /usr/share/Modules/init/bash /usr/share/lmod/lmod/init/bash; do",
            '      if [ -n "$init" ] && [ -f "$init" ]; then',
            '        . "$init" && break',
            "      fi",
            "    done",
            "  fi",
            "fi",
            "if ! type module >/dev/null 2>&1; then",
            "  echo 'error: the module command is not available in this shell' >&2",
            "  exit 1",
            "fi",
        ]
        lines += [f"module load {q(m)}" for m in p.modules]
        lines.append("")
    lines += [
        f"SRC={q(source_path(prefix, p))}",
        f"DST={q(install_path(prefix, p))}",
        "",
        f'echo "==> fetching {p.name} {p.git_ref}"',
        'rm -rf "$SRC"',
        f'git clone --depth 1 --branch {q(p.git_ref)} {q(lib["repo"])} "$SRC"',
        "",
        'echo "==> configuring"',
        'cmake -S "$SRC" -B "$SRC/build" \\',
    ]
    lines += [f"  -D {q(f)} \\" for f in flags[:-1]]
    lines.append(f"  -D {q(flags[-1])}")
    lines += [
        "",
        'echo "==> building"',
        'cmake --build "$SRC/build" -j "$(nproc)"',
        "",
        'echo "==> installing"',
        'rm -rf "$DST"',
        'cmake --install "$SRC/build"',
    ]
    if write_modulefile:
        mf = modulefile_path(prefix, p)
        lines += [
            "",
            f"mkdir -p {q(os.path.dirname(mf))}",
            f"cat > {q(mf)} <<'ENTITY_MODULEFILE'",
            modulefile_text(prefix, p).rstrip("\n"),
            "ENTITY_MODULEFILE",
        ]
    # the marker tells the tracker that this exact build finished successfully
    lines += [
        "",
        f"cat > \"$DST/{MARKER_FILE}\" <<'ENTITY_MARKER'",
        json.dumps(p.copy(status="installed").to_dict(), indent=2),
        "ENTITY_MARKER",
    ]
    if not keep_source:
        lines.append('rm -rf "$SRC"')
    lines += [f'echo "==> installed {p.key}"', ""]
    return "\n".join(lines)


def run_logged(cmd: list[str], log_file: str) -> int:
    """run a command, streaming its output to the terminal and a log file"""
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with open(log_file, "wb") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert proc.stdout is not None
        try:
            for line in iter(proc.stdout.readline, b""):
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
                log.write(line)
            return proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise


# ---------------------------------------------------------------------------
# tracker
# ---------------------------------------------------------------------------


class Tracker:
    """packages known in a prefix, persisted to <prefix>/packages.json"""

    def __init__(self, prefix: str):
        self.prefix = os.path.abspath(os.path.expanduser(prefix))
        self.path = os.path.join(self.prefix, TRACKER_FILE)
        self.packages: list[Package] = []
        self.settings = {"write_modulefiles": True, "keep_sources": False}
        self.load_error = ""
        self.detected = 0
        self.load()

    # ----- persistence -----

    def load(self) -> None:
        if os.path.isfile(self.path):
            try:
                with open(self.path) as f:
                    data = json.load(f)
                self.settings.update(data.get("settings", {}))
                self.packages = [Package.from_dict(d) for d in data.get("packages", [])]
            except (OSError, ValueError, TypeError) as e:
                backup = self.path + ".corrupt"
                shutil.copyfile(self.path, backup)
                self.load_error = f"could not read {tilde(self.path)} ({e}); backed up to {tilde(backup)}"
        self.reconcile()
        self.detect()

    def save(self) -> None:
        os.makedirs(self.prefix, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(
                {
                    "format": 1,
                    "settings": self.settings,
                    "packages": [p.to_dict() for p in self.packages],
                },
                f,
                indent=2,
            )
            f.write("\n")
        os.replace(tmp, self.path)

    # ----- queries -----

    def queued(self) -> list[Package]:
        return [p for p in self.packages if p.status == "queued"]

    def tracked(self) -> list[Package]:
        return sorted(
            (p for p in self.packages if p.status != "queued"),
            key=lambda p: (p.name, [-x for x in version_key(p.version)], p.key),
        )

    def find(self, key: str, queued: bool) -> Optional[Package]:
        for p in self.packages:
            if p.key == key and (p.status == "queued") == queued:
                return p
        return None

    # ----- state sync -----

    def reconcile(self) -> None:
        """update statuses from what is actually on disk"""
        for p in self.packages:
            if p.status == "queued":
                continue
            dst = install_path(self.prefix, p)
            marker = os.path.join(dst, MARKER_FILE)
            if p.status in ("pending", "failed") and os.path.isfile(marker):
                try:
                    with open(marker) as f:
                        built = json.load(f).get("build_id", "")
                except (OSError, ValueError):
                    built = ""
                if built and built == p.build_id:
                    p.status = "installed"
                    p.installed_at = time.strftime(
                        "%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(marker))
                    )
            elif p.status == "installed" and not os.path.isdir(dst):
                p.status = "missing"
            elif p.status == "missing" and os.path.isdir(dst):
                p.status = "installed"

    def detect(self) -> None:
        """pick up installs in the prefix that are not tracked yet (e.g. older ones)"""
        found: list[Package] = []
        kroot = os.path.join(self.prefix, "kokkos")
        for v in listdirs(kroot):
            for b in listdirs(os.path.join(kroot, v)):
                if b not in KOKKOS_BACKENDS:
                    continue
                for a in listdirs(os.path.join(kroot, v, b)):
                    if a in ("bin", "include", "lib", "lib64", "share"):
                        continue
                    found.append(Package("kokkos", v, backend=b, arch=a.upper()))
        aroot = os.path.join(self.prefix, "adios2")
        for v in listdirs(aroot):
            for m in listdirs(os.path.join(aroot, v)):
                if m in ADIOS2_MPI_MODES:
                    found.append(Package("adios2", v, mpi=m))

        for p in found:
            if self.find(p.key, queued=False):
                continue
            dst = install_path(self.prefix, p)
            if not os.path.isdir(os.path.join(dst, "include")):
                continue
            marker = os.path.join(dst, MARKER_FILE)
            if os.path.isfile(marker):
                try:
                    with open(marker) as f:
                        p = Package.from_dict(json.load(f))
                except (OSError, ValueError, TypeError):
                    pass
            else:
                p.modules = self._modules_from_modulefile(p)
                p.origin = "detected"
            p.status = "installed"
            p.installed_at = time.strftime(
                "%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(dst))
            )
            self.packages.append(p)
            self.detected += 1

    def _modules_from_modulefile(self, p: Package) -> list[str]:
        mf = modulefile_path(self.prefix, p)
        if not os.path.isfile(mf):
            return []
        try:
            with open(mf) as f:
                return [
                    ln.split()[2]
                    for ln in f
                    if ln.startswith("module load ") and len(ln.split()) >= 3
                ]
        except OSError:
            return []

    # ----- actions -----

    def write_scripts(self, pkgs: list[Package]) -> str:
        """write build scripts; the packages become `pending`. returns install.sh path"""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for i, p in enumerate(pkgs):
            # a rebuild takes over the entry of the existing install with the same key
            for other in list(self.packages):
                if other is not p and other.status != "queued" and other.key == p.key:
                    self.packages.remove(other)
            p.status = "pending"
            p.build_id = f"{stamp}-{i}"
            path = script_path(self.prefix, p)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(
                    build_script(
                        self.prefix,
                        p,
                        bool(self.settings.get("write_modulefiles", True)),
                        bool(self.settings.get("keep_sources", False)),
                    )
                )
            os.chmod(path, 0o755)
        agg = os.path.join(self.prefix, "install.sh")
        with open(agg, "w") as f:
            f.write("#!/usr/bin/env bash\n")
            f.write("# generated by entity's dependency manager: runs every pending build\n")
            f.write("set -e\n")
            for p in self.packages:
                if p.status in ("pending", "failed"):
                    f.write(f"bash {shlex.quote(script_path(self.prefix, p))}\n")
        os.chmod(agg, 0o755)
        self.save()
        return agg

    def _inside(self, path: str) -> bool:
        root = os.path.realpath(self.prefix)
        return os.path.realpath(path).startswith(root + os.sep)

    def _prune(self, d: str) -> None:
        while self._inside(d) and os.path.isdir(d) and not os.listdir(d):
            os.rmdir(d)
            d = os.path.dirname(d)

    def uninstall(self, p: Package) -> None:
        paths = [
            install_path(self.prefix, p),
            modulefile_path(self.prefix, p),
            script_path(self.prefix, p),
            log_path(self.prefix, p),
            source_path(self.prefix, p),
        ]
        for path in paths:
            if not self._inside(path):
                raise OSError(f"refusing to delete {path}: outside of {self.prefix}")
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            elif os.path.lexists(path):
                os.remove(path)
            else:
                continue
            self._prune(os.path.dirname(path))
        self.packages.remove(p)
        self.save()


def preset_packages(name: str) -> list[Package]:
    pre = PRESETS[name]
    mods = list(pre.get("modules", []))
    k, a = pre.get("kokkos", {}), pre.get("adios2", {})
    return [
        Package(
            "kokkos",
            LIBRARIES["kokkos"]["default_version"],
            modules=list(mods),
            backend=k.get("backend", "cpu"),
            arch=k.get("arch", "NATIVE"),
            extra_flags=list(k.get("extra_flags", [])),
            origin=f"preset {name}",
        ),
        Package(
            "adios2",
            LIBRARIES["adios2"]["default_version"],
            modules=list(mods),
            mpi=a.get("mpi", "mpi"),
            extra_flags=list(a.get("extra_flags", [])),
            origin=f"preset {name}",
        ),
    ]


# ---------------------------------------------------------------------------
# column UI
# ---------------------------------------------------------------------------


@dataclass
class Item:
    label: str
    right: str = ""
    hint: str = ""
    action: Optional[Callable[[], object]] = None  # enter (return False to not open child)
    toggle: Optional[Callable[[], object]] = None  # space
    child: Optional[Callable[[], "Column"]] = None  # opened to the side with enter/→
    preview: Optional[Callable[[], "Column"]] = None  # shown to the side, not opened
    delete: Optional[Callable[[], object]] = None  # d
    kind: str = "item"  # item | info | header | gap
    pair: int = 0
    key: str = ""

    @property
    def selectable(self) -> bool:
        return self.kind == "item"


def info(text: str, right: str = "", pair: int = 0) -> Item:
    return Item(text, right, kind="info", pair=pair)


def header(text: str) -> Item:
    return Item(text, kind="header")


def gap() -> Item:
    return Item("", kind="gap")


@dataclass
class Column:
    title: str
    items: list
    focus_key: str = ""  # item selected when the column is first opened


@dataclass
class Frame:
    builder: Callable[[], Column]
    sel: int = -1
    scroll: int = 0
    want_key: str = ""
    col: Optional[Column] = None


class App:
    def __init__(self, stdscr, prefix: str):
        self.stdscr = stdscr
        self.tracker = Tracker(prefix)
        self.stack: list[Frame] = [Frame(self.col_root)]
        self.drafts: dict[str, Package] = {}
        self.remote_versions: dict[str, list[str]] = {}
        self.msg = ""
        self.msg_pair = PAIR_OK
        self.quit = False

        if self.tracker.load_error:
            self.err(self.tracker.load_error)
        elif self.tracker.detected:
            self.tracker.save()
            self.note(
                f"found {self.tracker.detected} untracked install(s) in "
                f"{tilde(self.tracker.prefix)}; now tracked"
            )

        self._init_curses()

    def _init_curses(self) -> None:
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        self.stdscr.keypad(True)
        curses.noecho()
        curses.cbreak()
        if curses.has_colors():
            curses.start_color()
            curses.use_default_colors()
            curses.init_pair(PAIR_TITLE, COLOR_TITLE_FG, -1)
            curses.init_pair(PAIR_TEXT, COLOR_TEXT_FG, -1)
            curses.init_pair(PAIR_SELECTED, COLOR_SELECTED_FG, -1)
            curses.init_pair(PAIR_HINT, COLOR_HINT_FG, -1)
            curses.init_pair(PAIR_OK, COLOR_OK_FG, -1)
            curses.init_pair(PAIR_ERR, COLOR_ERR_FG, -1)
            curses.init_pair(PAIR_KEY, COLOR_KEY_FG, -1)
            curses.init_pair(PAIR_DIM, COLOR_DIM_FG, -1)

    def cp(self, pair_id: int) -> int:
        return curses.color_pair(pair_id) if curses.has_colors() else 0

    # ----- messages -----

    def ok(self, text: str) -> None:
        self.msg, self.msg_pair = text, PAIR_OK

    def err(self, text: str) -> None:
        self.msg, self.msg_pair = "error: " + text, PAIR_ERR

    def note(self, text: str) -> None:
        self.msg, self.msg_pair = text, PAIR_HINT

    # ----- navigation -----

    def open(self, builder: Callable[[], Column]) -> None:
        self.stack.append(Frame(builder))

    def back(self) -> None:
        if len(self.stack) > 1:
            self.stack.pop()

    def to_root(self, key: str = "") -> None:
        self.stack = self.stack[:1]
        self.stack[0].want_key = key

    def build(self) -> None:
        for fr in self.stack:
            fr.col = fr.builder()
            items = fr.col.items
            want = fr.want_key or (fr.col.focus_key if fr.sel < 0 else "")
            if want:
                for i, it in enumerate(items):
                    if it.key == want and it.selectable:
                        fr.sel = i
                        break
                fr.want_key = ""
            idx = [i for i, it in enumerate(items) if it.selectable]
            if not idx:
                fr.sel = -1
            elif fr.sel not in idx:
                after = [i for i in idx if i >= fr.sel]
                fr.sel = after[0] if after else idx[-1]

    def current(self) -> Optional[Item]:
        top = self.stack[-1]
        if top.col is None or top.sel < 0:
            return None
        return top.col.items[top.sel]

    def move(self, delta: int, wrap: bool = True) -> None:
        top = self.stack[-1]
        assert top.col is not None
        idx = [i for i, it in enumerate(top.col.items) if it.selectable]
        if not idx:
            return
        pos = idx.index(top.sel) if top.sel in idx else 0
        pos = (pos + delta) % len(idx) if wrap else max(0, min(len(idx) - 1, pos + delta))
        top.sel = idx[pos]

    # ----- drawing -----

    def put(self, y: int, x: int, s: str, attr: int = 0, maxw: Optional[int] = None) -> None:
        h, w = self.stdscr.getmaxyx()
        if y < 0 or y >= h or x < 0 or x >= w:
            return
        room = w - x
        if maxw is not None:
            room = min(room, maxw)
        if room <= 0:
            return
        try:
            self.stdscr.addstr(y, x, rtrunc(s, room), attr)
        except curses.error:
            pass

    def hline(self, y: int) -> None:
        _, w = self.stdscr.getmaxyx()
        try:
            self.stdscr.hline(y, 0, curses.ACS_HLINE | self.cp(PAIR_DIM), w)
        except curses.error:
            pass

    def draw_keybar(self, y: int, pairs: list[tuple[str, str]]) -> None:
        x = 2
        for key, action in pairs:
            self.put(y, x, key, self.cp(PAIR_KEY) | curses.A_BOLD)
            x += len(key) + 1
            self.put(y, x, action, self.cp(PAIR_DIM))
            x += len(action) + 3

    @staticmethod
    def natural_width(col: Column) -> int:
        best = len(col.title) + 2
        for it in col.items:
            n = len(it.label) + 2
            if it.right:
                n += len(it.right) + 2
            if it.child:
                n += 2
            best = max(best, n)
        return best + 2

    def draw_columns(self, top: int, bottom: int, w: int) -> None:
        entries = [(fr.col, fr, "trail") for fr in self.stack[:-1]]
        entries.append((self.stack[-1].col, self.stack[-1], "focus"))
        cur = self.current()
        builder = cur and (cur.child or cur.preview)
        if builder:
            try:
                entries.append((builder(), None, "preview"))
            except Exception:  # a preview must never crash the UI
                pass

        avail = w - 2
        nat = [self.natural_width(c) for c, _, _ in entries]
        width = [max(18, min(n, 56 if m == "focus" else 44)) for n, (_, _, m) in zip(nat, entries)]
        f = len(self.stack) - 1
        width[f] = min(width[f], avail)

        # priority: focused column, its parent, the preview, then older ancestors
        chosen = {f}
        used = width[f]
        order = [f - 1] + ([f + 1] if len(entries) > f + 1 else []) + list(range(f - 2, -1, -1))
        ancestors_fit = True
        for i in order:
            if i < 0 or (i < f and not ancestors_fit):
                continue
            if used + width[i] + 1 <= avail:
                chosen.add(i)
                used += width[i] + 1
            elif i < f:
                ancestors_fit = False  # keep the visible ancestors contiguous
        cols = sorted(chosen)

        # give leftover space to the rightmost columns
        left = avail - used
        for i in reversed(cols):
            extra = min(left, max(0, min(nat[i], 90) - width[i]))
            width[i] += extra
            left -= extra

        x = 1
        if cols[0] > 0:
            self.put(top, 0, "‹", self.cp(PAIR_KEY) | curses.A_BOLD)
        for n, i in enumerate(cols):
            col, fr, mode = entries[i]
            self.draw_column(col, fr, mode, x, width[i], top, bottom)
            x += width[i]
            if n < len(cols) - 1:
                try:
                    self.stdscr.vline(top, x, curses.ACS_VLINE | self.cp(PAIR_DIM), bottom - top + 1)
                except curses.error:
                    pass
                x += 1

    def draw_column(self, col: Column, fr: Optional[Frame], mode: str, x: int, cw: int, top: int, bottom: int) -> None:
        if mode == "focus":
            tattr = self.cp(PAIR_TITLE) | curses.A_BOLD
        else:
            tattr = self.cp(PAIR_DIM) | curses.A_BOLD
        self.put(top, x + 1, col.title, tattr, cw - 2)
        self.put(top + 1, x + 1, "─" * (cw - 2), self.cp(PAIR_DIM))

        y0 = top + 2
        view = max(1, bottom - y0 + 1)
        items = col.items
        n = len(items)
        sel = fr.sel if fr else -1
        scroll = fr.scroll if fr else 0
        if sel >= 0:
            if sel < scroll:
                scroll = sel - 1 if sel > 0 and items[sel - 1].kind == "header" else sel
            if sel >= scroll + view:
                scroll = sel - view + 1
        scroll = max(0, min(scroll, max(0, n - view)))
        if fr:
            fr.scroll = scroll

        for row, i in enumerate(range(scroll, min(n, scroll + view))):
            self.draw_item(items[i], y0 + row, x + 1, cw - 2, mode, i == sel)
        if scroll > 0:
            self.put(y0, x + cw - 1, "↑", self.cp(PAIR_KEY))
        if scroll + view < n:
            self.put(bottom, x + cw - 1, "↓", self.cp(PAIR_KEY))
        if n == 0:
            self.put(y0, x + 2, "(empty)", self.cp(PAIR_DIM))

    def draw_item(self, it: Item, y: int, x: int, inner: int, mode: str, selected: bool) -> None:
        preview = mode == "preview"
        if it.kind == "gap":
            return
        if it.kind == "header":
            attr = self.cp(PAIR_DIM if preview else PAIR_KEY) | curses.A_BOLD
            self.put(y, x, it.label, attr, inner)
            return
        if it.kind == "info":
            attr = self.cp(PAIR_DIM if preview else (it.pair or PAIR_DIM))
            right = ltrunc(it.right, max(0, inner - len(it.label) - 3))
            self.put(y, x + 1, it.label, attr, inner - 1 - (len(right) + 1 if right else 0))
            if right:
                self.put(y, x + inner - len(right), right, self.cp(PAIR_TEXT if not preview else PAIR_DIM))
            return

        if selected and mode == "focus":
            attr = self.cp(PAIR_SELECTED) | curses.A_REVERSE | curses.A_BOLD
        elif selected and mode == "trail":
            attr = self.cp(PAIR_TITLE) | curses.A_REVERSE
        elif preview:
            attr = self.cp(PAIR_DIM)
        else:
            attr = self.cp(it.pair or PAIR_TEXT)

        arrow = " ›" if it.child else ""
        right = ltrunc(it.right, max(inner // 2, inner - len(it.label) - 3 - len(arrow)))
        if selected and not preview:
            self.put(y, x, " " * inner, attr)
        label_w = inner - 1 - len(arrow) - (len(right) + 1 if right else 0)
        self.put(y, x + 1, it.label, attr, label_w)
        if right:
            rattr = attr if selected else self.cp(PAIR_DIM if preview else PAIR_HINT)
            self.put(y, x + inner - len(arrow) - len(right), right, rattr)
        if arrow:
            self.put(y, x + inner - len(arrow), arrow, attr if selected else self.cp(PAIR_DIM))

    def render(self, prompt: Optional[tuple[str, Optional[str]]] = None) -> None:
        self.build()
        scr = self.stdscr
        scr.erase()
        h, w = scr.getmaxyx()
        if h < 10 or w < 40:
            self.put(0, 0, "terminal too small", self.cp(PAIR_ERR))
            scr.refresh()
            return

        t = self.tracker
        self.put(0, 2, "entity · dependency manager", self.cp(PAIR_TITLE) | curses.A_BOLD)
        stats = (
            f"{sum(p.status == 'installed' for p in t.packages)} installed · "
            f"{len(t.queued())} queued · {tilde(t.prefix)}"
        )
        if w - len(stats) - 2 > 32:
            self.put(0, w - len(stats) - 2, stats, self.cp(PAIR_DIM))
        crumbs = " › ".join(fr.col.title for fr in self.stack if fr.col)
        self.put(1, 2, ltrunc(crumbs, w - 4), self.cp(PAIR_DIM))
        self.hline(2)

        self.draw_columns(3, h - 4, w)

        self.hline(h - 3)
        cur = self.current()
        if prompt is not None:
            label, buf = prompt
            self.put(h - 2, 2, label, self.cp(PAIR_KEY) | curses.A_BOLD)
            if buf is not None:
                x0 = 2 + len(label) + 1
                shown = ltrunc(buf, max(1, w - x0 - 2))
                self.put(h - 2, x0, shown, self.cp(PAIR_TEXT) | curses.A_BOLD)
                self.draw_keybar(h - 1, [("enter", "confirm"), ("esc", "cancel"), ("ctrl-u", "clear")])
                scr.move(h - 2, min(w - 1, x0 + len(shown)))
        else:
            if self.msg:
                self.put(h - 2, 2, self.msg, self.cp(self.msg_pair) | curses.A_BOLD)
            elif cur and cur.hint:
                self.put(h - 2, 2, cur.hint, self.cp(PAIR_HINT))
            keys = [("↑↓", "move")]
            if cur and cur.child:
                keys.append(("→/enter", "open"))
            elif cur and cur.action:
                keys.append(("enter", "select"))
            if cur and cur.toggle:
                keys.append(("space", "toggle"))
            if len(self.stack) > 1:
                keys.append(("←", "back"))
            if cur and cur.delete:
                keys.append(("d", "delete"))
            keys.append(("q", "quit"))
            self.draw_keybar(h - 1, keys)
        scr.refresh()

    # ----- inline input -----

    def prompt(self, label: str, initial: str = "") -> Optional[str]:
        buf = list(initial)
        try:
            curses.curs_set(1)
        except curses.error:
            pass
        try:
            while True:
                self.render(prompt=(label + ":", "".join(buf)))
                try:
                    ch = self.stdscr.get_wch()
                except curses.error:
                    continue
                if isinstance(ch, str):
                    if ch in ("\n", "\r"):
                        return "".join(buf).strip()
                    if ch == "\x1b":
                        return None
                    if ch in ("\x7f", "\x08"):
                        if buf:
                            buf.pop()
                    elif ch == "\x15":  # ctrl-u
                        buf.clear()
                    elif ch == "\x17":  # ctrl-w
                        s = "".join(buf).rstrip()
                        buf = list(s[: s.rfind(" ") + 1] if " " in s else "")
                    elif ch.isprintable():
                        buf.append(ch)
                elif ch == curses.KEY_BACKSPACE:
                    if buf:
                        buf.pop()
                elif ch == curses.KEY_ENTER:
                    return "".join(buf).strip()
        finally:
            try:
                curses.curs_set(0)
            except curses.error:
                pass

    def choose(self, question: str, options: dict[str, str]) -> Optional[str]:
        """single-key choice in the status line; returns the chosen key or None"""
        hint = " · ".join(f"[{k}] {v}" for k, v in options.items())
        while True:
            self.render(prompt=(f"{question}   {hint} · [esc] cancel", None))
            ch = self.stdscr.getch()
            if ch == curses.KEY_RESIZE:
                continue
            if ch == 27:
                return None
            c = chr(ch).lower() if 0 <= ch < 256 else ""
            if c in options:
                return c
            if c in ("q",):
                return None

    def confirm(self, question: str) -> bool:
        return self.choose(question, {"y": "yes", "n": "no"}) == "y"

    # ----- external processes -----

    def suspend(self) -> None:
        curses.def_prog_mode()
        curses.endwin()

    def resume(self) -> None:
        curses.reset_prog_mode()
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        self.stdscr.clear()
        self.stdscr.refresh()

    # ----- actions -----

    def last_modules(self) -> list[str]:
        q = self.tracker.queued()
        if q:
            return list(q[-1].modules)
        done = [p for p in self.tracker.packages if p.status == "installed"]
        if done:
            return list(max(done, key=lambda p: p.installed_at).modules)
        return []

    def draft(self, name: str) -> Package:
        if name not in self.drafts:
            self.drafts[name] = Package(
                name, LIBRARIES[name]["default_version"], modules=self.last_modules()
            )
        return self.drafts[name]

    def fetch_versions(self, name: str) -> None:
        repo = LIBRARIES[name]["repo"]
        self.note(f"fetching {name} release tags from {repo} …")
        self.render()
        try:
            out = subprocess.run(
                ["git", "ls-remote", "--tags", "--refs", repo],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            ).stdout
        except (OSError, subprocess.SubprocessError) as e:
            self.err(f"could not list tags: {e}")
            return
        pre = LIBRARIES[name]["tag_prefix"]
        tags = []
        for line in out.splitlines():
            tag = line.split("refs/tags/")[-1].strip()
            if pre and tag.startswith(pre):
                tag = tag[len(pre) :]
            if re.fullmatch(r"\d+\.\d+(\.\d+)*", tag):
                tags.append(tag)
        tags.sort(key=version_key, reverse=True)
        self.remote_versions[name] = tags[:15]
        self.ok(f"found {len(tags)} {name} releases (showing the newest {min(15, len(tags))})")

    def custom_version(self, p: Package, editing: bool) -> None:
        v = self.prompt(f"{p.name} version (release, tag or branch)")
        if not v:
            return
        p.version = v.replace(" ", "")
        self.open(lambda: self.col_modules(p, editing))

    def toggle_module(self, p: Package, m: str) -> None:
        if m in p.modules:
            p.modules.remove(m)
        else:
            p.modules.append(m)

    def add_module(self, p: Package) -> None:
        v = self.prompt("module(s) to load, space-separated")
        for m in (v or "").split():
            if m not in p.modules:
                p.modules.append(m)

    def set_backend(self, p: Package, backend: str) -> None:
        p.backend = backend
        if p.arch not in KOKKOS_ARCHS[backend]:
            p.arch = KOKKOS_ARCHS[backend][0]

    def add_flag(self, p: Package) -> None:
        v = self.prompt("cmake flag (KEY=VALUE)")
        if v:
            p.extra_flags.append(re.sub(r"^-D\s*", "", v))

    def edit_flag(self, p: Package, i: int) -> None:
        v = self.prompt("edit flag (empty removes it)", p.extra_flags[i])
        if v is None:
            return
        if v:
            p.extra_flags[i] = re.sub(r"^-D\s*", "", v)
        else:
            p.extra_flags.pop(i)

    def _replace_queued(self, p: Package) -> bool:
        t = self.tracker
        dups = [q for q in t.queued() if q.key == p.key and q is not p]
        for q in dups:
            t.packages.remove(q)
        return bool(dups)

    def finish(self, p: Package, editing: bool) -> None:
        replaced = self._replace_queued(p)
        if not editing:
            p.status = "queued"
            self.tracker.packages.append(p)
            self.drafts.pop(p.name, None)
        self.tracker.save()
        verb = "updated" if editing else "queued"
        self.ok(f"{verb} {p.key}" + (" (replaced an identical queue entry)" if replaced else ""))
        self.to_root("q:" + p.key)

    def unqueue(self, p: Package) -> None:
        if p in self.tracker.packages:
            self.tracker.packages.remove(p)
            self.tracker.save()
        self.ok(f"removed {p.key} from the queue")
        self.to_root()

    def requeue(self, p: Package) -> None:
        q = p.copy(status="queued", build_id="", installed_at="", origin="")
        self._replace_queued(q)
        self.tracker.packages.append(q)
        self.tracker.save()
        self.ok(f"queued a rebuild of {q.key}")
        self.to_root("q:" + q.key)

    def apply_preset(self, name: str) -> None:
        pkgs = preset_packages(name)
        for p in pkgs:
            self._replace_queued(p)
            self.tracker.packages.append(p)
        self.tracker.save()
        self.ok(f"preset '{name}' queued " + " and ".join(p.key for p in pkgs) + " (edit them from the queue)")
        self.to_root("q:" + pkgs[0].key)

    def uninstall(self, p: Package) -> None:
        what = "uninstall" if p.status == "installed" else "remove"
        if not self.confirm(f"{what} {p.key}? its files under the prefix are deleted"):
            self.note("cancelled")
            return
        try:
            self.tracker.uninstall(p)
        except OSError as e:
            self.err(str(e))
            return
        self.ok(f"{'uninstalled' if what == 'uninstall' else 'removed'} {p.key}")
        self.to_root()

    def install_queue(self) -> None:
        q = self.tracker.queued()
        if not q:
            self.note("the queue is empty")
            return
        c = self.choose(
            f"install {len(q)} package(s)?",
            {"r": "build now", "s": "only write scripts"},
        )
        if c is None:
            self.note("cancelled")
            return
        try:
            agg = self.tracker.write_scripts(q)
        except OSError as e:
            self.err(str(e))
            return
        if c == "r":
            self.run_builds(q, regenerate=False)
        else:
            self.ok(f"scripts written · run {tilde(agg)} (statuses update on the next launch)")
        self.to_root("i:" + q[0].key)

    def run_builds(self, pkgs: list[Package], regenerate: bool = True) -> None:
        t = self.tracker
        if regenerate:
            try:
                t.write_scripts(pkgs)
            except OSError as e:
                self.err(str(e))
                return
        results: list[tuple[Package, int]] = []
        current: Optional[Package] = None
        self.suspend()
        try:
            for i, p in enumerate(pkgs, 1):
                current = p
                print(f"\n\033[1;34m==> [{i}/{len(pkgs)}] {p.key}\033[0m", flush=True)
                rc = run_logged(["bash", script_path(t.prefix, p)], log_path(t.prefix, p))
                results.append((p, rc))
                current = None
                if rc != 0:
                    print(f"\033[1;31m==> {p.key} failed (exit {rc}); log: {log_path(t.prefix, p)}\033[0m")
        except KeyboardInterrupt:
            print("\n\033[1;31m==> interrupted\033[0m")
            if current is not None:
                results.append((current, 130))
        finally:
            t.reconcile()
            for p, rc in results:
                if rc != 0 and p.status != "installed":
                    p.status = "failed"
            t.save()
            print("\n\033[1msummary\033[0m")
            for p in pkgs:
                color = {"installed": 32, "failed": 31}.get(p.status, 33)
                print(f"  \033[{color}m{STATUS_GLYPH.get(p.status, '?')} {p.key}: {p.status}\033[0m")
            if any(p.status == "installed" for p in pkgs) and t.settings.get("write_modulefiles", True):
                print(
                    "\nmodulefiles are in "
                    f"{os.path.join(t.prefix, 'modules')}; enable them with\n"
                    f"  module use --append {os.path.join(t.prefix, 'modules')}"
                )
            try:
                input("\npress enter to return to the dependency manager… ")
            except (EOFError, KeyboardInterrupt):
                pass
            self.resume()
        done = sum(p.status == "installed" for p in pkgs)
        if done == len(pkgs):
            self.ok(f"installed {done} package(s)")
        else:
            self.err(f"{len(pkgs) - done} of {len(pkgs)} build(s) did not finish; see the logs")

    def change_prefix(self) -> None:
        v = self.prompt("install prefix", tilde(self.tracker.prefix))
        if not v:
            return
        self.tracker = Tracker(os.path.expanduser(v))
        if self.tracker.load_error:
            self.err(self.tracker.load_error)
        else:
            self.ok(f"switched to {tilde(self.tracker.prefix)}")

    def toggle_setting(self, name: str) -> None:
        s = self.tracker.settings
        s[name] = not s.get(name, False)
        if os.path.isdir(self.tracker.prefix):
            self.tracker.save()

    # ----- columns -----

    def col_root(self) -> Column:
        t = self.tracker
        queued, tracked = t.queued(), t.tracked()
        items = [
            Item(
                "add library",
                hint="queue kokkos or adios2: version → modules → build options",
                child=self.col_libraries,
                key="add",
            ),
            Item(
                "apply cluster preset",
                hint="queue a ready-made kokkos + adios2 pair for a known cluster",
                child=self.col_presets,
                key="preset",
            ),
            Item(
                "install queued",
                right=str(len(queued)),
                hint="generate build scripts for the queue and run them",
                action=self.install_queue,
                pair=PAIR_OK,
                key="install",
            )
            if queued
            else info("install queued", "queue is empty"),
            Item(
                "settings",
                hint="install prefix, modulefiles, sources",
                child=self.col_settings,
                key="settings",
            ),
            Item("quit", action=lambda: setattr(self, "quit", True), key="quit"),
            gap(),
            header(f"to install ({len(queued)})"),
        ]
        for p in queued:
            items.append(
                Item(
                    f"+ {p.name} {p.version}",
                    right=p.options_summary(),
                    hint="→ details & edit · d removes it from the queue",
                    child=lambda p=p: self.col_queued(p),
                    delete=lambda p=p: self.unqueue(p),
                    key="q:" + p.key,
                )
            )
        if not queued:
            items.append(info("nothing queued"))
        counts = [
            f"{sum(p.status == st for p in tracked)} {st}"
            for st in ("installed", "pending", "failed", "missing")
            if any(p.status == st for p in tracked)
        ]
        items += [gap(), header("installed" + (f" ({', '.join(counts)})" if counts else ""))]
        for p in tracked:
            items.append(
                Item(
                    f"{STATUS_GLYPH.get(p.status, '?')} {p.name} {p.version}",
                    right=p.options_summary(),
                    hint=STATUS_HINT.get(p.status, ""),
                    child=lambda p=p: self.col_package(p),
                    delete=lambda p=p: self.uninstall(p),
                    pair=STATUS_PAIR.get(p.status, 0),
                    key="i:" + p.key,
                )
            )
        if not tracked:
            items.append(info("nothing installed in this prefix"))
        return Column("packages", items)

    def col_libraries(self) -> Column:
        return Column(
            "add library",
            [
                Item(
                    name,
                    right=lib["default_version"],
                    hint=lib["description"],
                    child=lambda n=name: self.col_versions(self.draft(n), False),
                    key=name,
                )
                for name, lib in LIBRARIES.items()
            ],
        )

    def col_versions(self, p: Package, editing: bool) -> Column:
        lib = LIBRARIES[p.name]
        versions: list[str] = []
        for v in (
            [p.version, lib["default_version"]]
            + self.remote_versions.get(p.name, [])
            + [q.version for q in self.tracker.packages if q.name == p.name]
        ):
            if v and v not in versions:
                versions.append(v)
        versions.sort(key=version_key, reverse=True)
        installed = {
            q.version
            for q in self.tracker.packages
            if q.name == p.name and q.status == "installed"
        }

        def pick(v: str) -> None:
            p.version = v

        items = []
        for v in versions:
            tags = (["default"] if v == lib["default_version"] else []) + (
                ["installed"] if v in installed else []
            )
            items.append(
                Item(
                    f"{'●' if v == p.version else '○'} {v}",
                    right=", ".join(tags),
                    hint="enter picks this version and continues · space only selects it",
                    action=lambda v=v: pick(v),
                    toggle=lambda v=v: pick(v),
                    child=lambda: self.col_modules(p, editing),
                    key="v:" + v,
                )
            )
        fetched = p.name in self.remote_versions
        items += [
            gap(),
            Item(
                "other version…",
                hint="any release, tag or branch (e.g. 4.7.01 or develop)",
                action=lambda: self.custom_version(p, editing),
            ),
            Item(
                "refresh list from remote" if fetched else "list versions from remote",
                hint=f"fetch release tags from {lib['repo']}",
                action=lambda: self.fetch_versions(p.name),
            ),
        ]
        return Column(f"{p.name} · version", items, focus_key="v:" + p.version)

    def col_modules(self, p: Package, editing: bool) -> Column:
        known: list[str] = []
        # stable order, so toggling does not move entries around
        for m in [m for q in self.tracker.packages for m in q.modules] + list(p.modules):
            if m not in known:
                known.append(m)
        items: list[Item] = [info("loaded for the build & by the modulefile")]
        for m in known:
            mark = f"[{p.modules.index(m) + 1}]" if m in p.modules else "[ ]"
            items.append(
                Item(
                    f"{mark} {m}",
                    hint="space/enter toggles · numbers give the load order",
                    action=lambda m=m: self.toggle_module(p, m),
                    toggle=lambda m=m: self.toggle_module(p, m),
                    key="m:" + m,
                )
            )
        items.append(
            Item(
                "+ add module…",
                hint="e.g. gcc/14.2.0 (several can be separated by spaces)",
                action=lambda: self.add_module(p),
            )
        )
        if p.modules:
            items.append(Item("clear selection", action=p.modules.clear))
        items += [
            gap(),
            Item(
                "next: build options",
                right=f"{len(p.modules)} selected",
                hint="continue to backend / architecture / cmake flags",
                child=lambda: self.col_config(p, editing),
                pair=PAIR_OK,
                key="next",
            ),
        ]
        return Column(f"{p.name} {p.version} · modules", items)

    def col_choice(
        self,
        title: str,
        options: list[str],
        get: Callable[[], str],
        set_: Callable[[str], None],
        custom: str = "",
    ) -> Column:
        cur = get()
        opts = ([cur] if cur not in options else []) + list(options)

        def pick(v: str) -> None:
            set_(v)
            self.back()

        def pick_custom() -> None:
            v = self.prompt(custom)
            if v:
                pick(v)

        items = [
            Item(f"{'●' if o == cur else '○'} {o}", action=lambda o=o: pick(o), key=o)
            for o in opts
        ]
        if custom:
            items += [gap(), Item("other…", hint=custom, action=pick_custom)]
        return Column(title, items, focus_key=cur)

    def col_config(self, p: Package, editing: bool) -> Column:
        items: list[Item] = []
        if p.name == "kokkos":
            items += [
                Item(
                    "backend",
                    right=p.backend,
                    hint="space cycles · →/enter lists the options",
                    toggle=lambda: self.set_backend(p, cycle(p.backend, KOKKOS_BACKENDS)),
                    child=lambda: self.col_choice(
                        "backend",
                        KOKKOS_BACKENDS,
                        lambda: p.backend,
                        lambda v: self.set_backend(p, v),
                    ),
                ),
                Item(
                    "architecture",
                    right=p.arch,
                    hint="Kokkos_ARCH_<name>; NATIVE targets the build machine's cpu",
                    child=lambda: self.col_choice(
                        f"{p.backend} architecture",
                        KOKKOS_ARCHS[p.backend],
                        lambda: p.arch,
                        lambda v: setattr(p, "arch", v.upper()),
                        custom="architecture name, as in Kokkos_ARCH_<name>",
                    ),
                ),
            ]
        else:
            items.append(
                Item(
                    "mpi",
                    right=p.mpi,
                    hint="space cycles · build with or without MPI support",
                    toggle=lambda: setattr(p, "mpi", cycle(p.mpi, ADIOS2_MPI_MODES)),
                    child=lambda: self.col_choice(
                        "mpi", ADIOS2_MPI_MODES, lambda: p.mpi, lambda v: setattr(p, "mpi", v)
                    ),
                )
            )

        def cycle_std() -> None:
            p.cxx_standard = cycle(p.cxx_standard, CXX_STANDARDS)

        items += [
            Item(
                "c++ standard",
                right=f"auto ({p.cxx_std()})" if not p.cxx_standard else str(p.cxx_standard),
                hint="space/enter cycles · auto: 20, or 17 for kokkos < 5",
                action=cycle_std,
                toggle=cycle_std,
            ),
            Item(
                "extra cmake flags",
                right=str(len(p.extra_flags)) if p.extra_flags else "none",
                hint="additional -D options, e.g. compilers or library roots",
                child=lambda: self.col_flags(p),
            ),
            gap(),
            info("installs to"),
            info("  " + tilde(install_path(self.tracker.prefix, p))),
            info("module " + p.key),
        ]
        if self.tracker.find(p.key, queued=False):
            items.append(info("! already installed: it will be rebuilt", pair=PAIR_HINT))
        dup = self.tracker.find(p.key, queued=True)
        if dup is not None and dup is not p:
            items.append(info("! already queued: it will be replaced", pair=PAIR_HINT))
        items += [
            gap(),
            Item(
                "✓ save changes" if editing else "✓ add to queue",
                hint="back to the package list; add more or install the queue",
                action=lambda: self.finish(p, editing),
                pair=PAIR_OK,
                key="finish",
            ),
        ]
        return Column(f"{p.name} {p.version} · options", items)

    def col_flags(self, p: Package) -> Column:
        items: list[Item] = [info("each is passed to cmake as -D <flag>")]
        for i, f in enumerate(p.extra_flags):
            items.append(
                Item(
                    f,
                    hint="enter edits · d deletes",
                    action=lambda i=i: self.edit_flag(p, i),
                    delete=lambda i=i: p.extra_flags.pop(i),
                )
            )
        items.append(
            Item(
                "+ add flag…",
                hint="KEY=VALUE, e.g. CMAKE_CXX_COMPILER=CC",
                action=lambda: self.add_flag(p),
            )
        )
        return Column("extra cmake flags", items)

    def details(self, p: Package) -> list[Item]:
        rows = [info("version", p.version)]
        if p.name == "kokkos":
            rows += [info("backend", p.backend), info("architecture", p.arch)]
        else:
            rows.append(info("mpi", p.mpi))
        rows.append(info("c++ standard", str(p.cxx_std())))
        rows.append(info("modules", "" if p.modules else "none"))
        rows += [info(f"  {i + 1}. {m}") for i, m in enumerate(p.modules)]
        rows.append(info("cmake flags", "" if p.extra_flags else "none"))
        rows += [info(f"  -D {f}") for f in p.extra_flags]
        rows.append(info("path", tilde(install_path(self.tracker.prefix, p))))
        if p.origin:
            rows.append(info("origin", p.origin))
        return rows

    def col_queued(self, p: Package) -> Column:
        items = self.details(p) + [
            gap(),
            Item(
                "edit",
                hint="walk through version → modules → options again",
                child=lambda: self.col_versions(p, True),
            ),
            Item("remove from queue", action=lambda: self.unqueue(p), pair=PAIR_ERR),
        ]
        return Column(f"queued · {p.name} {p.version}", items)

    def col_package(self, p: Package) -> Column:
        t = self.tracker
        items = [info("status", p.status, pair=STATUS_PAIR.get(p.status, 0))]
        items += self.details(p)
        if p.installed_at:
            items.append(info("installed", p.installed_at))
        if os.path.isfile(modulefile_path(t.prefix, p)):
            items.append(info("module", p.key))
        if os.path.isfile(script_path(t.prefix, p)):
            items.append(info("script", tilde(script_path(t.prefix, p))))
        if os.path.isfile(log_path(t.prefix, p)):
            items.append(info("log", tilde(log_path(t.prefix, p))))
        items.append(gap())
        if p.status in ("pending", "failed"):
            items.append(
                Item(
                    "build now",
                    hint="run the build script here (output is also saved to the log)",
                    action=lambda: self.run_builds([p]),
                    pair=PAIR_OK,
                )
            )
        if p.status in ("installed", "missing", "failed"):
            items.append(
                Item(
                    "queue a rebuild",
                    hint="add a copy with the same settings to the queue (editable there)",
                    action=lambda: self.requeue(p),
                )
            )
        items.append(
            Item(
                "uninstall" if p.status == "installed" else "remove",
                hint="delete install dir, modulefile, script and log of this package",
                action=lambda: self.uninstall(p),
                pair=PAIR_ERR,
            )
        )
        return Column(f"{p.name} {p.version}", items)

    def col_presets(self) -> Column:
        items = []
        for name in PRESETS:
            k = PRESETS[name].get("kokkos", {})
            items.append(
                Item(
                    name,
                    right=f"{k.get('backend', 'cpu')} · {k.get('arch', 'NATIVE')}",
                    hint="enter queues this kokkos + adios2 pair; edit or add more afterwards",
                    action=lambda n=name: self.apply_preset(n),
                    preview=lambda n=name: self.col_preset_preview(n),
                    key=name,
                )
            )
        return Column("cluster presets", items)

    def col_preset_preview(self, name: str) -> Column:
        items: list[Item] = []
        for p in preset_packages(name):
            items += [header(p.name)] + self.details(p)[:-1] + [gap()]
        return Column(f"preset · {name}", items)

    def col_settings(self) -> Column:
        t = self.tracker
        s = t.settings
        mods = os.path.join(t.prefix, "modules")
        return Column(
            "settings",
            [
                Item(
                    "install prefix",
                    right=tilde(t.prefix),
                    hint="where packages, modulefiles and the tracker live",
                    action=self.change_prefix,
                ),
                Item(
                    "write modulefiles",
                    right="on" if s.get("write_modulefiles", True) else "off",
                    hint="space/enter toggles",
                    action=lambda: self.toggle_setting("write_modulefiles"),
                    toggle=lambda: self.toggle_setting("write_modulefiles"),
                ),
                Item(
                    "keep sources after build",
                    right="on" if s.get("keep_sources", False) else "off",
                    hint="space/enter toggles · sources go to <prefix>/src",
                    action=lambda: self.toggle_setting("keep_sources"),
                    toggle=lambda: self.toggle_setting("keep_sources"),
                ),
                gap(),
                info("to use the modulefiles, add to your shell rc:"),
                info(f"  module use --append {tilde(mods)}"),
                gap(),
                info("tracker file"),
                info("  " + tilde(t.path)),
            ],
        )

    # ----- main loop -----

    def handle(self, ch: int) -> None:
        cur = self.current()
        if ch == curses.KEY_RESIZE:
            return
        self.msg = ""
        if ch in (ord("q"), ord("Q")):
            self.quit = True
        elif ch in (curses.KEY_UP, ord("k")):
            self.move(-1)
        elif ch in (curses.KEY_DOWN, ord("j")):
            self.move(+1)
        elif ch == curses.KEY_PPAGE:
            self.move(-10, wrap=False)
        elif ch == curses.KEY_NPAGE:
            self.move(+10, wrap=False)
        elif ch in (curses.KEY_HOME, ord("g")):
            self.move(-10**6, wrap=False)
        elif ch in (curses.KEY_END, ord("G")):
            self.move(+10**6, wrap=False)
        elif ch in (curses.KEY_LEFT, ord("h"), ord("b"), curses.KEY_BACKSPACE, 127, 8, 27):
            self.back()
        elif cur is None:
            return
        elif ch in (curses.KEY_RIGHT, ord("l")):
            if cur.child:
                self.open(cur.child)
        elif ch in (curses.KEY_ENTER, 10, 13):
            if cur.action and cur.action() is False:
                return
            if cur.child:
                self.open(cur.child)
        elif ch == ord(" "):
            fn = cur.toggle or (cur.action if not cur.child else None)
            if fn:
                fn()
        elif ch in (ord("d"), ord("x"), curses.KEY_DC):
            if cur.delete:
                cur.delete()

    def run(self) -> None:
        while not self.quit:
            self.render()
            ch = self.stdscr.getch()
            try:
                self.handle(ch)
            except Exception as e:  # keep the UI alive; report instead
                self.err(f"{type(e).__name__}: {e}")
        if self.tracker.packages and os.path.isdir(self.tracker.prefix):
            self.tracker.save()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="entity dependency manager: build, track and remove kokkos/adios2 installs"
    )
    ap.add_argument(
        "--prefix",
        default=os.environ.get("ENTITY_DEPS_PREFIX", DEFAULT_PREFIX),
        help="install prefix (default: $ENTITY_DEPS_PREFIX or ~/.entity)",
    )
    ap.add_argument("--list", action="store_true", help="print tracked packages and exit")
    args = ap.parse_args()

    if args.list:
        t = Tracker(args.prefix)
        if t.load_error:
            print("error:", t.load_error, file=sys.stderr)
        for p in t.queued() + t.tracked():
            print(f"{p.status:10} {p.key}")
        return 0

    locale.setlocale(locale.LC_ALL, "")
    os.environ.setdefault("ESCDELAY", "25")
    try:
        curses.wrapper(lambda scr: App(scr, args.prefix).run())
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
