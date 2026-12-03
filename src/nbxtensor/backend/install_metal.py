"""`python -m nbxtensor install-metal`: install Triton for the Apple GPU — the project's own wheels (Triton built with
TRITON_EXT_ENABLED=1, and triton-ext's AppleGPU backend as `nbx-triton-apple`), downloaded from the release of the
project's fork, github.com/NeuroBrix/triton-ext. The AppleGPU backend is imperatormk's (triton-lang/triton-ext#126).

PyPI publishes no Triton for macOS, so a Mac has no Triton after `pip install nbxtensor`. The wheels are fetched from
the URLs written below, each checked against the sha256 written beside it (`pip --require-hashes`), with `--no-deps`:
never through an extra index and never by a package name pip would look up on PyPI — anyone can publish a package
named "triton-apple-backend" there (dependency confusion). A machine other than an Apple-silicon Mac, or a Python the
table does not cover, is refused by name.

A Python is covered only once its wheels are PUBLISHED (`published_tags`): the table names what a release will carry
and its sha256, the release's own asset list, read live, says what it carries now. A tag whose assets are not uploaded
yet is refused by name, never handed to pip as a URL that answers 404; an asset list that cannot be read is refused by
name too (`MetalReleaseUnreadable`), never guessed.
"""
from __future__ import annotations

import json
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
from typing import Dict, FrozenSet, List, Tuple

#: the only place the wheels are fetched from: the releases of the project's fork of triton-ext
RELEASES = "https://github.com/NeuroBrix/triton-ext/releases/download/"
#: the same releases' descriptions (asset lists) through GitHub's REST API, by release tag
RELEASES_API = "https://api.github.com/repos/NeuroBrix/triton-ext/releases/tags/"
#: seconds one read of a release's asset list may take before it is refused by name: a network bound, not a hardware
#: fact; long enough for a slow link to answer a few kilobytes of JSON, short enough that setup never hangs on it
RELEASE_READ_TIMEOUT_S = 20
#: the certificate authorities macOS itself ships: the python.org installer's Python trusts no authority until its
#: "Install Certificates" step is run (pip carries its own), so the read trusts the system's bundle too on macOS
MACOS_SYSTEM_CA = "/etc/ssl/cert.pem"

#: the Metal wheels per CPython tag: (URL of the release asset, sha256 of the file), Triton first within each build;
#: a tag absent here is refused by name. Two releases of the project's fork: apple-v0.1.0+triton3.8.0 (2026-11-07),
#: Triton 3.8.0 (git 4a15f415) built with TRITON_EXT_ENABLED=1 and nbx-triton-apple 0.1.0 for CPython 3.12, macOS 15.0
#: arm64; apple-v0.1.0+triton3.8.0-macos14 (2026-11-09), the same sources for CPython 3.10-3.13, macOS 14.0 arm64. A Mac
#: on macOS 15 or later under CPython 3.12 installs the 15.0 build, any other covered Mac the 14.0 build (`wheels`).
#: CPython 3.14 and 3.15 joined the macos14 release (2026-12-03): 3.14 from the same sources; 3.15 from Triton 4a15f415
#: with upstream's own MAX_PYTHON (3, 15) bump (git 12d320ee) and a backend whose torch bridge is built only where torch
#: is (torch 2.14 publishes no 3.15 build; its native Metal runtime serves it).
#: sha256 read on the downloaded assets (each matches the release's SHA256SUMS).
METAL_WHEELS: dict = {
    "cp310": (
        (RELEASES + "apple-v0.1.0%2Btriton3.8.0-macos14/triton-3.8.0%2Bgit4a15f415.nbx1-cp310-cp310-macosx_14_0_arm64.whl",
         "77d9c1e43c77a490264ad810a0a624f15963b120eff96384bf2c921748352f8c"),
        (RELEASES + "apple-v0.1.0%2Btriton3.8.0-macos14/nbx_triton_apple-0.1.0-cp310-cp310-macosx_14_0_arm64.whl",
         "4ac872b376f113e40c15772aa81a3c95b2e83a412f4bbfb12211129cec03b284"),
    ),
    "cp311": (
        (RELEASES + "apple-v0.1.0%2Btriton3.8.0-macos14/triton-3.8.0%2Bgit4a15f415.nbx1-cp311-cp311-macosx_14_0_arm64.whl",
         "8af8dbce2acb4d32de26b3e745696bd52fea6f54723fe96cb229c9feee70668c"),
        (RELEASES + "apple-v0.1.0%2Btriton3.8.0-macos14/nbx_triton_apple-0.1.0-cp311-cp311-macosx_14_0_arm64.whl",
         "fd6a9e309d0f37c719d33e921267dc6413edd406920055fed1563ad942062148"),
    ),
    "cp312": (
        (RELEASES + "apple-v0.1.0%2Btriton3.8.0/triton-3.8.0%2Bgit4a15f415.nbx1-cp312-cp312-macosx_15_0_arm64.whl",
         "b9084dc93ae7f1468062a03e713d49c9add9a1c9a609fae753a7b32a13b7a223"),
        (RELEASES + "apple-v0.1.0%2Btriton3.8.0/nbx_triton_apple-0.1.0-cp312-cp312-macosx_15_0_arm64.whl",
         "b9ed95c983b220b1fbf1300481b1e2f52a0435c10ee618ef7ccf60a132fe263c"),
        (RELEASES + "apple-v0.1.0%2Btriton3.8.0-macos14/triton-3.8.0%2Bgit4a15f415.nbx1-cp312-cp312-macosx_14_0_arm64.whl",
         "daad78ec3e8a8cfe28dc531f9372aaf7d5a16a347b59d2df2759866f78c7c78f"),
        (RELEASES + "apple-v0.1.0%2Btriton3.8.0-macos14/nbx_triton_apple-0.1.0-cp312-cp312-macosx_14_0_arm64.whl",
         "f09c969635255f67350a3ca4f9ef2fa416934193cea3dd5b2b930ff9d78c6bab"),
    ),
    "cp313": (
        (RELEASES + "apple-v0.1.0%2Btriton3.8.0-macos14/triton-3.8.0%2Bgit4a15f415.nbx1-cp313-cp313-macosx_14_0_arm64.whl",
         "4099a5199cc4b0114aae75a325a139acdc737b2d7ed56493c27a3ca4e7a5a703"),
        (RELEASES + "apple-v0.1.0%2Btriton3.8.0-macos14/nbx_triton_apple-0.1.0-cp313-cp313-macosx_14_0_arm64.whl",
         "21d96a90e3d74c6bd4a478610de4135a2fb71bed245f10684ba5eab7829528c7"),
    ),
    "cp314": (
        (RELEASES + "apple-v0.1.0%2Btriton3.8.0-macos14/triton-3.8.0%2Bgit4a15f415.nbx1-cp314-cp314-macosx_14_0_arm64.whl",
         "307178740f59059100e80a1d478c0408fa98d366bd24ee20b26ced5310c07d48"),
        (RELEASES + "apple-v0.1.0%2Btriton3.8.0-macos14/nbx_triton_apple-0.1.0-cp314-cp314-macosx_14_0_arm64.whl",
         "fc546ce668f71a8d9b2539c8f1983e7acfc31cd003bf2e86c0341f89c0c6d6ea"),
    ),
    "cp315": (
        (RELEASES + "apple-v0.1.0%2Btriton3.8.0-macos14/triton-3.8.0%2Bgit12d320ee.nbx1-cp315-cp315-macosx_14_0_arm64.whl",
         "ab5838504a1dc8e83599a8c4a31a733272a50c3c5d072e0d1abd9e6994b060ae"),
        (RELEASES + "apple-v0.1.0%2Btriton3.8.0-macos14/nbx_triton_apple-0.1.0-cp315-cp315-macosx_14_0_arm64.whl",
         "49c94c1e34671ecf7d92fe5041efd77d6e8f5f26df434485504df810baac6378"),
    ),
}


class InstallMetalRefused(RuntimeError):
    """This machine or this Python has no published Metal wheels in this version's table."""


class MetalReleaseUnreadable(InstallMetalRefused):
    """A release's asset list could not be read: which Pythons have published wheels cannot be said on this machine."""


#: release tag (as written in the table's URLs) -> download URLs of its uploaded assets; read once per process
_RELEASE_ASSETS: Dict[str, FrozenSet[str]] = {}


def _tls_context() -> ssl.SSLContext:
    """Python's default trust (SSL_CERT_FILE and the interpreter's own store) and, on macOS, the system's bundle."""
    context = ssl.create_default_context()
    if platform.system() == "Darwin":
        context.load_verify_locations(cafile=MACOS_SYSTEM_CA)
    return context


def _read_release_assets(release: str) -> FrozenSet[str]:
    """The download URLs of the assets uploaded to `release`, read from GitHub's releases API; a named refusal when the
    answer cannot be read (network, HTTP status, timeout, or a body without an asset list)."""
    request = urllib.request.Request(RELEASES_API + release, headers={
        "Accept": "application/vnd.github+json", "User-Agent": "nbxtensor-install-metal"})
    try:
        with urllib.request.urlopen(request, timeout=RELEASE_READ_TIMEOUT_S, context=_tls_context()) as answer:
            assets = json.load(answer)["assets"]
        return frozenset(a["browser_download_url"] for a in assets if a["state"] == "uploaded")
    except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as exc:
        raise MetalReleaseUnreadable(
            f"the asset list of release {release} of github.com/NeuroBrix/triton-ext could not be read "
            f"({type(exc).__name__}: {exc}): which Pythons have published Metal wheels cannot be said.") from exc


def _release_assets(release: str) -> FrozenSet[str]:
    if release not in _RELEASE_ASSETS:
        _RELEASE_ASSETS[release] = _read_release_assets(release)
    return _RELEASE_ASSETS[release]


def _release_of(url: str) -> str:
    """The release tag a table URL lives under (`.../download/<tag>/<asset>` -> `<tag>`)."""
    if not url.startswith(RELEASES):
        raise InstallMetalRefused(f"not an asset of the fork's releases: {url}")
    return url[len(RELEASES):].split("/", 1)[0]


def _unpublished(tag: str) -> List[str]:
    """The URLs of `tag`'s table entries not uploaded to their release yet (every build of the tag, so the plan,
    which judges a Python without its macOS, and `wheels` agree)."""
    return [url for url, _sha in METAL_WHEELS[tag] if url not in _release_assets(_release_of(url))]


def published_tags() -> Tuple[str, ...]:
    """The CPython tags of `METAL_WHEELS` whose every asset is published, ascending by version: the Pythons the Metal
    branch covers. Raises `MetalReleaseUnreadable` when a release's asset list cannot be read."""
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
    return "".join(f"{url} --hash=sha256:{sha}\n" for url, sha in entries)


def main(version: str, dry_run: bool = False) -> int:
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
