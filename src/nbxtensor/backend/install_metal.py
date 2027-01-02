"""`python -m nbxtensor install-metal`: install Triton for the Apple GPU - the project's own wheels (Triton built with
TRITON_EXT_ENABLED=1, and triton-ext's AppleGPU backend as `nbx-triton-apple`), downloaded from the release of the
project's fork, github.com/NeuroBrix/triton-ext. The AppleGPU backend is imperatormk's (triton-lang/triton-ext#126).

PyPI publishes no Triton for macOS, so a Mac has no Triton after `pip install nbxtensor`. The wheels are fetched from
the URLs written below, each checked against the sha256 written beside it (`pip --require-hashes`), with `--no-deps`:
never through an extra index and never by a package name pip would look up on PyPI - anyone can publish a package
named "triton-apple-backend" there (dependency confusion). A machine other than an Apple-silicon Mac, or a Python the
table does not cover, is refused by name.

A Python is covered only once its wheels are PUBLISHED (`published_tags`): the table names what a release will carry
and its sha256, the release's own asset list, read live, says what it carries now. A tag whose assets are not uploaded
yet is refused by name, never handed to pip as a URL that answers 404; an asset list that cannot be read is refused by
name too (`MetalReleaseUnreadable`), never guessed.
"""
from __future__ import annotations

import logging
import os
import platform
import re
import ssl
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from urllib.parse import unquote
from typing import Dict, List, Tuple

__all__ = [
    "RELEASES", "RELEASE_READ_TIMEOUT_S", "PUBLISHED_STATUSES", "NOT_PUBLISHED_STATUS", "MACOS_SYSTEM_CA",
    "METAL_WHEELS", "InstallMetalRefused", "MetalReleaseUnreadable", "published_tags", "wheels", "pip_command",
    "requirements_text", "main",
]

#: the only place the wheels are fetched from: the releases of the project's fork of triton-ext
RELEASES = "https://github.com/NeuroBrix/triton-ext/releases/download/"
#: seconds one publication check of a wheel URL may take before it is refused by name: a network bound, not a hardware
#: fact; long enough for a slow link to answer a HEAD request, short enough that setup never hangs on it
RELEASE_READ_TIMEOUT_S = 20
#: what the releases' download URL answers a HEAD request, redirects NOT followed (the same URL pip fetches; no API, so
#: no API rate limit): an uploaded asset redirects to its storage, an asset not uploaded yet is not found
PUBLISHED_STATUSES = frozenset({200, 301, 302, 303, 307, 308})
NOT_PUBLISHED_STATUS = 404
#: the certificate authorities macOS itself ships: the python.org installer's Python trusts no authority until its
#: "Install Certificates" step is run (pip carries its own), so the read trusts the system's bundle too on macOS
MACOS_SYSTEM_CA = "/etc/ssl/cert.pem"

#: the Metal wheels per CPython tag: (URL of the release asset, sha256 of the file), Triton first within each build;
#: a tag absent here is refused by name. Two releases of the project's fork (2027-01-02), the same sources:
#: apple-v0.1.1+triton3.8.0, Triton 3.8.0 (git 4a15f415) built with TRITON_EXT_ENABLED=1 and nbx-triton-apple 0.1.1 for
#: CPython 3.12, macOS 15.0 arm64; apple-v0.1.1+triton3.8.0-macos14, CPython 3.10-3.15, macOS 14.0 arm64. A Mac on
#: macOS 15 or later under CPython 3.12 installs the 15.0 build, any other covered Mac the 14.0 build (`wheels`).
#: nbx-triton-apple 0.1.1 chooses between two bfloat16 values in float: Metal's compiler loses a choice made between two
#: `bfloat` registers, and a masked store then wrote wrong numbers (triton-lang/triton-ext#230). The Triton wheels are
#: the files of 0.1.0. CPython 3.15 takes Triton 4a15f415 with upstream's own MAX_PYTHON (3, 15) bump (git 12d320ee).
#: sha256 read on the downloaded assets (each matches the release's SHA256SUMS).
METAL_WHEELS: dict = {
    "cp310": (
        (RELEASES + "apple-v0.1.1%2Btriton3.8.0-macos14/triton-3.8.0%2Bgit4a15f415.nbx1-cp310-cp310-macosx_14_0_arm64.whl",
         "77d9c1e43c77a490264ad810a0a624f15963b120eff96384bf2c921748352f8c"),
        (RELEASES + "apple-v0.1.1%2Btriton3.8.0-macos14/nbx_triton_apple-0.1.1-cp310-cp310-macosx_14_0_arm64.whl",
         "5d66290f0411f7e4aaa13046db83a22e6a595907a78d16d4112adf915c2511fa"),
    ),
    "cp311": (
        (RELEASES + "apple-v0.1.1%2Btriton3.8.0-macos14/triton-3.8.0%2Bgit4a15f415.nbx1-cp311-cp311-macosx_14_0_arm64.whl",
         "8af8dbce2acb4d32de26b3e745696bd52fea6f54723fe96cb229c9feee70668c"),
        (RELEASES + "apple-v0.1.1%2Btriton3.8.0-macos14/nbx_triton_apple-0.1.1-cp311-cp311-macosx_14_0_arm64.whl",
         "9ff1fea599d9d8d5b1b6d111ce5c35f66f9e83e70c386c5cb4fa89d2cebdf768"),
    ),
    "cp312": (
        (RELEASES + "apple-v0.1.1%2Btriton3.8.0/triton-3.8.0%2Bgit4a15f415.nbx1-cp312-cp312-macosx_15_0_arm64.whl",
         "b9084dc93ae7f1468062a03e713d49c9add9a1c9a609fae753a7b32a13b7a223"),
        (RELEASES + "apple-v0.1.1%2Btriton3.8.0/nbx_triton_apple-0.1.1-cp312-cp312-macosx_15_0_arm64.whl",
         "49a10563304dc646f81e7820948edaa73a728ac465f5cfeca88fc1f2f277ebe9"),
        (RELEASES + "apple-v0.1.1%2Btriton3.8.0-macos14/triton-3.8.0%2Bgit4a15f415.nbx1-cp312-cp312-macosx_14_0_arm64.whl",
         "daad78ec3e8a8cfe28dc531f9372aaf7d5a16a347b59d2df2759866f78c7c78f"),
        (RELEASES + "apple-v0.1.1%2Btriton3.8.0-macos14/nbx_triton_apple-0.1.1-cp312-cp312-macosx_14_0_arm64.whl",
         "f4bb28c587a786fb7840cb5154ec6c0c7d164a7bc854a53321bb59b1022588b7"),
    ),
    "cp313": (
        (RELEASES + "apple-v0.1.1%2Btriton3.8.0-macos14/triton-3.8.0%2Bgit4a15f415.nbx1-cp313-cp313-macosx_14_0_arm64.whl",
         "4099a5199cc4b0114aae75a325a139acdc737b2d7ed56493c27a3ca4e7a5a703"),
        (RELEASES + "apple-v0.1.1%2Btriton3.8.0-macos14/nbx_triton_apple-0.1.1-cp313-cp313-macosx_14_0_arm64.whl",
         "aadc08d26091033ea2e1b6eeff839ad67432651f110b0f2e217716df6d6ec18f"),
    ),
    "cp314": (
        (RELEASES + "apple-v0.1.1%2Btriton3.8.0-macos14/triton-3.8.0%2Bgit4a15f415.nbx1-cp314-cp314-macosx_14_0_arm64.whl",
         "307178740f59059100e80a1d478c0408fa98d366bd24ee20b26ced5310c07d48"),
        (RELEASES + "apple-v0.1.1%2Btriton3.8.0-macos14/nbx_triton_apple-0.1.1-cp314-cp314-macosx_14_0_arm64.whl",
         "3bb3f4d4171b36ce0e8598bcd5fc0f6daeb23a7113bb7348b5ea131223193000"),
    ),
    "cp315": (
        (RELEASES + "apple-v0.1.1%2Btriton3.8.0-macos14/triton-3.8.0%2Bgit12d320ee.nbx1-cp315-cp315-macosx_14_0_arm64.whl",
         "ab5838504a1dc8e83599a8c4a31a733272a50c3c5d072e0d1abd9e6994b060ae"),
        (RELEASES + "apple-v0.1.1%2Btriton3.8.0-macos14/nbx_triton_apple-0.1.1-cp315-cp315-macosx_14_0_arm64.whl",
         "6c19ac0b6ea023a0fb5bb368a16590f63905089a046d861589ce09a736a9c660"),
    ),
}


class InstallMetalRefused(RuntimeError):
    """This machine or this Python has no published Metal wheels in this version's table."""


class MetalReleaseUnreadable(InstallMetalRefused):
    """A wheel's publication could not be read: which Pythons have published wheels cannot be said on this machine."""


#: table URL -> whether its asset is uploaded; read once per process
_PUBLISHED: Dict[str, bool] = {}


def _tls_context() -> ssl.SSLContext:
    """Python's default trust (SSL_CERT_FILE and the interpreter's own store) and, on macOS, the system's bundle."""
    context = ssl.create_default_context()
    if platform.system() == "Darwin":
        context.load_verify_locations(cafile=MACOS_SYSTEM_CA)
    return context


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is the answer itself (the asset exists), never followed: nothing is downloaded."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _read_published(url: str) -> bool:
    """Whether the release asset at `url` is uploaded, by a HEAD request on the URL pip fetches, redirects not followed;
    a named refusal when the answer says neither (network, timeout, any other HTTP status)."""
    if not url.startswith(RELEASES):
        raise InstallMetalRefused(f"not an asset of the fork's releases: {url}")
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "nbxtensor-install-metal"})
    opener = urllib.request.build_opener(_NoRedirect, urllib.request.HTTPSHandler(context=_tls_context()))
    try:
        with opener.open(request, timeout=RELEASE_READ_TIMEOUT_S) as answer:
            status = answer.status
    except urllib.error.HTTPError as exc:
        status = exc.code
    except (urllib.error.URLError, OSError) as exc:
        status = exc
    if status in PUBLISHED_STATUSES:
        return True
    if status == NOT_PUBLISHED_STATUS:
        return False
    said = f"HTTP {status}" if isinstance(status, int) else f"{type(status).__name__}: {status}"
    raise MetalReleaseUnreadable(
        f"whether {unquote(url.rsplit('/', 1)[1])} is published on github.com/NeuroBrix/triton-ext could not be read "
        f"({said}): which Pythons have published Metal wheels cannot be said.")


def _is_published(url: str) -> bool:
    if url not in _PUBLISHED:
        _PUBLISHED[url] = _read_published(url)
    return _PUBLISHED[url]


def _unpublished(tag: str) -> List[str]:
    """The URLs of `tag`'s table entries not uploaded to their release yet (every build of the tag, so the plan,
    which judges a Python without its macOS, and `wheels` agree)."""
    return [url for url, _sha in METAL_WHEELS[tag] if not _is_published(url)]


def published_tags() -> Tuple[str, ...]:
    """The CPython tags of `METAL_WHEELS` whose every asset is published, ascending by version: the Pythons the Metal
    branch covers. Raises `MetalReleaseUnreadable` when a wheel's publication cannot be read."""
    ordered = sorted(METAL_WHEELS, key=lambda t: (int(t[2]), int(t[3:])))
    return tuple(t for t in ordered if not _unpublished(t))


def _python_tag() -> str:
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def wheels(version: str) -> List[Tuple[str, str]]:
    """[(url, sha256)] of the wheels this machine installs, or a named refusal."""
    if not (platform.system() == "Darwin" and platform.machine() == "arm64"):
        raise InstallMetalRefused(
            f"install-metal installs Triton for the Apple GPU and runs on an Apple-silicon Mac only (this machine: "
            f"{platform.system()} {platform.machine()}). Elsewhere Triton comes from PyPI with nbxtensor.")
    tag = _python_tag()
    if tag not in METAL_WHEELS:
        covered = ", ".join(sorted(METAL_WHEELS)) or "none yet"
        raise InstallMetalRefused(
            f"nbxtensor {version} carries no Metal wheels for Python {sys.version_info.major}.{sys.version_info.minor} "
            f"({tag}); covered: {covered}.")
    missing = _unpublished(tag)
    if missing:
        raise InstallMetalRefused(
            f"the Metal wheels of nbxtensor {version} for Python {sys.version_info.major}.{sys.version_info.minor} "
            f"({tag}) are not published yet: {', '.join(unquote(u.rsplit('/', 1)[1]) for u in missing)} not in the release; "
            f"published: {', '.join(published_tags()) or 'none yet'}.")
    # A tag may carry one build per minimum macOS (the wheels' platform tag, e.g. macosx_15_0 and macosx_14_0): the
    # Mac installs the NEWEST build its macOS satisfies; one too old for every build is refused by name.
    builds: dict = {}
    for url, sha in METAL_WHEELS[tag]:
        builds.setdefault(_min_macos(url), []).append((url, sha))
    have = _macos_version()
    fits = [need for need in builds if have >= need]
    if not fits:
        need = min(builds)
        raise InstallMetalRefused(
            f"macOS {'.'.join(map(str, need))} required for now: the Metal wheels of nbxtensor {version} are built for "
            f"macOS {'.'.join(map(str, need))} and later (this Mac: macOS {'.'.join(map(str, have))}).")
    return builds[max(fits)]


def _min_macos(url: str) -> Tuple[int, int]:
    """The lowest macOS a wheel installs on, read from its platform tag (`macosx_15_0_arm64` -> (15, 0))."""
    m = re.search(r"-macosx_(\d+)_(\d+)_arm64\.whl$", url)
    if m is None:
        raise InstallMetalRefused(f"not a macOS arm64 wheel: {url}")
    return int(m.group(1)), int(m.group(2))


def _macos_version() -> Tuple[int, int]:
    parts = [int(p) for p in (platform.mac_ver()[0] or "0").split(".")[:2]]
    return (parts + [0])[0], (parts + [0])[1]


def pip_command(requirements: str) -> List[str]:
    """pip on this interpreter, from a requirements file of URLs and hashes only: no index is read, nothing else."""
    return [sys.executable, "-m", "pip", "install", "--no-deps", "--require-hashes", "--no-index", "-r", requirements]


def _wheel_identity(url: str) -> Tuple[str, str]:
    """(distribution, version) a wheel installs, read from its file name (PEP 427: `{name}-{version}-...whl`, the
    version's `+` URL-quoted in a release asset)."""
    name, version = unquote(url.rsplit("/", 1)[1]).split("-")[:2]
    return name.replace("_", "-"), version


def _installed_version(dist: str):
    """The version of `dist` installed in this interpreter, or None."""
    from importlib import metadata
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def requirements_text(entries: List[Tuple[str, str]]) -> str:
    """The (url, sha256) `entries` as a pip requirements file, one hash-pinned wheel a line."""
    return "".join(f"{url} --hash=sha256:{sha}\n" for url, sha in entries)


def main(version: str, dry_run: bool = False) -> int:
    """Install the Metal wheels of `version` in this interpreter (`dry_run`: say what would be); the exit code."""
    try:
        entries = wheels(version)
    except InstallMetalRefused as exc:
        print(f"install-metal: {exc}", file=sys.stderr)
        return 1
    wanted = [_wheel_identity(url) for url, _sha in entries]
    if all(_installed_version(d) == v for d, v in wanted):
        # the pinned wheels are this interpreter's already: nothing is downloaded (131 MB on every call before)
        print(f"Triton for Metal already installed ({', '.join(f'{d} {v}' for d, v in wanted)}).")
        return 0
    text = requirements_text(entries)
    if dry_run:
        print(text, end="")
        print(" ".join(pip_command("<these lines>")))
        return 0
    fd, path = tempfile.mkstemp(prefix="nbxtensor-metal-", suffix=".txt")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        print(f"Installing Triton for Metal ({', '.join(f'{d} {v}' for d, v in wanted)})...")
        # pip's own Collecting/Downloading lines only with NBX_LOG=debug; its progress bar stays
        quiet = [] if logging.getLogger(__name__).isEnabledFor(logging.DEBUG) else ["-q"]
        cmd = pip_command(path)
        cmd[4:4] = quiet                    # after `pip install`, the requirements file last
        return subprocess.call(cmd)
    finally:
        os.unlink(path)
