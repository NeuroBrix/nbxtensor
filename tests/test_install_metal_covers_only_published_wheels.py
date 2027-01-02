"""A Python is covered for the Metal branch only once its wheels are PUBLISHED: `published_tags()` asks each wheel URL
`METAL_WHEELS` names, by a HEAD request on the URL pip fetches with redirects not followed (an uploaded asset
redirects, one not uploaded yet answers 404; no API, so no API rate limit), and a tag counts only when every asset its
entries name is published. The table stays the integrity check (URL and sha256); coverage is table AND published.
When the missing assets are uploaded, coverage grows by itself, with no code change.

Found on a Mac (2026-12-03, Python 3.15): the table named cp314/cp315 wheels not yet uploaded, `neurobrix setup`
planned the install and `install-metal` stopped on HTTP 404 instead of the plan's python-scope refusal. qa (same day):
a read through api.github.com is limited to 60 requests per hour per address, and a limit must never become a refusal.

What this test would do if the code were wrong: a table tag whose wheels are not uploaded counted as covered (red),
`wheels()` handing pip a URL that answers 404 (red), an answer that says neither read as "not published" or as
"published" instead of a named refusal (red), the API or a followed redirect used (red). No network: the reader or the
opener is replaced."""
from __future__ import annotations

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
    monkeypatch.setattr(M, "_PUBLISHED", {})
    monkeypatch.setattr(M, "_read_published", lambda url: url in up)


def test_a_table_tag_whose_wheels_are_not_uploaded_is_not_covered(monkeypatch):
    _published(monkeypatch, "cp314", "cp315")
    assert M.published_tags() == ("cp310", "cp311", "cp312", "cp313")


def test_every_python_of_the_releases_is_covered_once_its_wheels_are_uploaded(monkeypatch):
    _published(monkeypatch)
    assert M.published_tags() == ("cp310", "cp311", "cp312", "cp313", "cp314", "cp315")


def test_wheels_refuses_an_unpublished_tag_by_name_and_names_the_missing_asset(monkeypatch):
    _mac(monkeypatch)
    _published(monkeypatch, "cp315")
    monkeypatch.setattr(M, "_python_tag", lambda: "cp315")
    with pytest.raises(M.InstallMetalRefused, match=r"not published yet.*nbx_triton_apple-0\.1\.1-cp315") as refused:
        M.wheels("0.1.18")
    assert "cp314" in str(refused.value)                       # the published tags are said
    calls = []
    monkeypatch.setattr(M.subprocess, "call", lambda *a, **k: calls.append(a) or 0)
    assert M.main("0.1.18") == 1 and not calls                 # pip never asked for a URL that answers 404


def test_a_tag_with_one_asset_missing_is_not_covered(monkeypatch):
    _published(monkeypatch)
    triton_cp313 = M.METAL_WHEELS["cp313"][0][0]
    reader = M._read_published
    monkeypatch.setattr(M, "_read_published", lambda url: url != triton_cp313 and reader(url))
    assert "cp313" not in M.published_tags() and "cp312" in M.published_tags()


def test_a_published_tag_is_covered_and_installs_as_before(monkeypatch):
    _mac(monkeypatch, macos="15.4")
    _published(monkeypatch, "cp314", "cp315")
    monkeypatch.setattr(M, "_python_tag", lambda: "cp312")
    assert "cp312" in M.published_tags()
    assert M.wheels("0.1.18") == list(M.METAL_WHEELS["cp312"][:2])        # the macOS 15.0 build, as before


def test_each_wheel_url_is_asked_once_per_process(monkeypatch):
    _published(monkeypatch)
    reader, seen = M._read_published, []
    monkeypatch.setattr(M, "_read_published", lambda url: seen.append(url) or reader(url))
    M.published_tags()
    M.published_tags()
    assert sorted(seen) == sorted(url for entries in M.METAL_WHEELS.values() for url, _ in entries)


class _Opener:
    """Stands for the opener `_read_published` builds: records the request and its handlers, answers `outcome`."""

    def __init__(self, outcome, seen):
        self.outcome, self.seen = outcome, seen

    def open(self, request, timeout):
        self.seen.update(url=request.full_url, method=request.get_method(), timeout=timeout)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        outcome = self.outcome

        class Answer:
            status = outcome

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False
        return Answer()


def _opener(monkeypatch, outcome):
    seen = {}
    monkeypatch.setattr(M, "_tls_context", lambda: None)       # the trust store is its own test: portable on Linux

    def build_opener(*handlers):
        seen["handlers"] = handlers
        return _Opener(outcome, seen)
    monkeypatch.setattr(M.urllib.request, "build_opener", build_opener)
    return seen


def _http(code):
    return urllib.error.HTTPError("https://x", code, "x", {}, None)


@pytest.mark.parametrize("outcome, published", [(200, True), (_http(302), True), (_http(404), False)])
def test_a_head_on_the_download_url_says_published_or_not_with_redirects_not_followed(monkeypatch, outcome, published):
    url = M.METAL_WHEELS["cp313"][0][0]
    seen = _opener(monkeypatch, outcome)
    assert M._read_published(url) is published
    assert seen["url"] == url and seen["method"] == "HEAD" and seen["timeout"] == M.RELEASE_READ_TIMEOUT_S
    assert M._NoRedirect in seen["handlers"]                   # a redirect is the answer, nothing is downloaded
    assert not url.startswith("https://api.github.com")


def test_a_redirect_is_never_followed():
    assert M._NoRedirect().redirect_request(None, None, 302, "Found", {}, "https://objects.example/x") is None


@pytest.mark.parametrize("failure", [
    urllib.error.URLError("nodename nor servname provided"),
    _http(403),
    _http(503),
    TimeoutError("timed out"),
])
def test_an_answer_that_says_neither_is_a_named_refusal(monkeypatch, failure):
    monkeypatch.setattr(M, "_PUBLISHED", {})
    _opener(monkeypatch, failure)
    with pytest.raises(M.MetalReleaseUnreadable, match=r"could not be read"):
        M.published_tags()
    assert issubclass(M.MetalReleaseUnreadable, M.InstallMetalRefused)
    _mac(monkeypatch)
    monkeypatch.setattr(M, "_python_tag", lambda: "cp313")
    with pytest.raises(M.MetalReleaseUnreadable):
        M.wheels("0.1.18")


def test_a_url_outside_the_forks_releases_is_refused_by_name():
    with pytest.raises(M.InstallMetalRefused, match="not an asset of the fork"):
        M._read_published("https://example.org/triton.whl")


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
