"""A Python is covered for the Metal branch only once its wheels are PUBLISHED: `published_tags()` reads the asset list
of each release `METAL_WHEELS` names (GitHub's releases API, by tag) and a tag counts only when every asset its
entries name is uploaded there. The table stays the integrity check (URL and sha256); coverage is table AND published.
When the missing assets are uploaded, coverage grows by itself, with no code change.

Found on a Mac (2026-12-03, Python 3.15): the table named cp314/cp315 wheels not yet uploaded, `neurobrix setup`
planned the install and `install-metal` stopped on HTTP 404 instead of the plan's python-scope refusal.

What this test would do if the code were wrong: a table tag whose wheels are not uploaded counted as covered (red),
`wheels()` handing pip a URL that answers 404 (red), an unreadable asset list read as "nothing published" or as
"everything published" instead of a named refusal (red). No network: the reader is replaced."""
from __future__ import annotations

import io
import json
import urllib.error

import pytest

from nbxtensor.backend import install_metal as M


def _mac(monkeypatch, macos="15.4"):
    monkeypatch.setattr(M.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(M.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(M.platform, "mac_ver", lambda: (macos, ("", "", ""), "arm64"))


def _published(monkeypatch, *unpublished_tags):
    """The releases as they read when every asset of the table is uploaded except those of `unpublished_tags`."""
    up = {url for tag, entries in M.METAL_WHEELS.items() if tag not in unpublished_tags for url, _ in entries}
    monkeypatch.setattr(M, "_RELEASE_ASSETS", {}, raising=False)
    monkeypatch.setattr(M, "_read_release_assets",
                        lambda release: frozenset(u for u in up if u.startswith(M.RELEASES + release + "/")),
                        raising=False)


def test_a_table_tag_whose_wheels_are_not_uploaded_is_not_covered(monkeypatch):
    _published(monkeypatch, "cp314", "cp315")
    assert M.published_tags() == ("cp310", "cp311", "cp312", "cp313")


def test_wheels_refuses_an_unpublished_tag_by_name_and_names_the_missing_asset(monkeypatch):
    _mac(monkeypatch)
    _published(monkeypatch, "cp315")
    monkeypatch.setattr(M, "_python_tag", lambda: "cp315")
    with pytest.raises(M.InstallMetalRefused, match=r"not published yet.*nbx_triton_apple-0\.1\.0-cp315") as refused:
        M.wheels("0.1.18")
    assert "cp314" in str(refused.value)                       # the published tags are said
    calls = []
    monkeypatch.setattr(M.subprocess, "call", lambda *a, **k: calls.append(a) or 0)
    assert M.main("0.1.18") == 1 and not calls                 # pip never asked for a URL that answers 404


def test_a_tag_with_one_asset_missing_is_not_covered(monkeypatch):
    _published(monkeypatch)
    triton_cp313 = M.METAL_WHEELS["cp313"][0][0]
    reader = M._read_release_assets
    monkeypatch.setattr(M, "_read_release_assets", lambda release: reader(release) - {triton_cp313})
    assert "cp313" not in M.published_tags() and "cp312" in M.published_tags()


def test_a_published_tag_is_covered_and_installs_as_before(monkeypatch):
    _mac(monkeypatch, macos="15.4")
    _published(monkeypatch, "cp314", "cp315")
    monkeypatch.setattr(M, "_python_tag", lambda: "cp312")
    assert "cp312" in M.published_tags()
    assert M.wheels("0.1.18") == list(M.METAL_WHEELS["cp312"][:2])        # the macOS 15.0 build, as before


def test_the_asset_list_is_read_once_per_release(monkeypatch):
    _published(monkeypatch)
    reader, seen = M._read_release_assets, []
    monkeypatch.setattr(M, "_read_release_assets", lambda release: seen.append(release) or reader(release))
    M.published_tags()
    M.published_tags()
    assert sorted(seen) == sorted({url[len(M.RELEASES):].split("/")[0]
                                   for entries in M.METAL_WHEELS.values() for url, _ in entries})


@pytest.mark.parametrize("failure", [
    urllib.error.URLError("nodename nor servname provided"),
    urllib.error.HTTPError("https://api.github.com/x", 403, "rate limit exceeded", {}, None),
    TimeoutError("timed out"),
])
def test_an_unreadable_asset_list_is_a_named_refusal(monkeypatch, failure):
    monkeypatch.setattr(M, "_RELEASE_ASSETS", {}, raising=False)

    def urlopen(*a, **k):
        raise failure
    monkeypatch.setattr(M.urllib.request, "urlopen", urlopen, raising=False)
    with pytest.raises(M.MetalReleaseUnreadable, match=r"could not be read"):
        M.published_tags()
    assert issubclass(M.MetalReleaseUnreadable, M.InstallMetalRefused)
    _mac(monkeypatch)
    monkeypatch.setattr(M, "_python_tag", lambda: "cp313")
    with pytest.raises(M.MetalReleaseUnreadable):
        M.wheels("0.1.18")


def test_the_reader_counts_only_uploaded_assets_by_their_download_url(monkeypatch):
    monkeypatch.setattr(M, "_RELEASE_ASSETS", {}, raising=False)
    release = "apple-v0.1.0%2Btriton3.8.0"
    body = {"tag_name": "apple-v0.1.0+triton3.8.0", "assets": [
        {"name": "a.whl", "state": "uploaded", "browser_download_url": M.RELEASES + release + "/a.whl"},
        {"name": "b.whl", "state": "starter", "browser_download_url": M.RELEASES + release + "/b.whl"},
    ]}
    asked = {}

    def urlopen(request, timeout, context):
        asked["url"], asked["timeout"], asked["context"] = request.full_url, timeout, type(context).__name__
        return io.BytesIO(json.dumps(body).encode())
    monkeypatch.setattr(M.urllib.request, "urlopen", urlopen, raising=False)
    assert M._read_release_assets(release) == frozenset({M.RELEASES + release + "/a.whl"})
    assert asked == {"url": M.RELEASES_API + release, "timeout": M.RELEASE_READ_TIMEOUT_S, "context": "SSLContext"}


@pytest.mark.parametrize("system, loaded", [("Darwin", [M.MACOS_SYSTEM_CA]), ("Linux", [])])
def test_on_macos_the_read_trusts_the_systems_authorities_too(monkeypatch, system, loaded):
    """The python.org installer's Python trusts no authority until "Install Certificates" is run: on such a Mac the read
    failed TLS (found 2026-12-03). Red if macOS's own bundle is not loaded beside Python's default trust."""
    seen = []

    class Context:
        def load_verify_locations(self, cafile):
            seen.append(cafile)
    monkeypatch.setattr(M.ssl, "create_default_context", lambda: Context(), raising=False)
    monkeypatch.setattr(M.platform, "system", lambda: system)
    assert isinstance(M._tls_context(), Context) and seen == loaded


def test_a_release_answer_without_an_asset_list_is_a_named_refusal(monkeypatch):
    monkeypatch.setattr(M.urllib.request, "urlopen", lambda request, timeout, context: io.BytesIO(b'{"message": "x"}'),
                        raising=False)
    with pytest.raises(M.MetalReleaseUnreadable, match="could not be read"):
        M._read_release_assets("apple-v0.1.0%2Btriton3.8.0")
