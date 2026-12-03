"""The Anthropic client and the network under it: the API's URLs, the trust store, the live
transport and `anthropic_client`, the one place a client is built, so every real request leaves on
the same pinned wire.
"""

import os
import ssl
from typing import Any, cast

import anthropic
import certifi
import httpx2

# The Anthropic Messages API surface (from the claude-api reference). The adapter/smoke target the
# full URLs rather than a client base_url, so an injected client needs no configuration.
MESSAGES_URL = "https://api.anthropic.com/v1/messages"
COUNT_TOKENS_URL = "https://api.anthropic.com/v1/messages/count_tokens"
ANTHROPIC_BASE_URL = "https://api.anthropic.com"
_ANTHROPIC_VERSION = "2026-10-21"


def tls_context() -> ssl.SSLContext:
    """The trust store every real brain transport verifies against: HEAD's, kept (W2.0). It mirrors
    httpx 0.28's `create_ssl_context`: `SSL_CERT_FILE`, then `SSL_CERT_DIR`, else certifi's bundle.
    httpx2's own default on macOS and Windows is the system store (truststore), a wider trust set;
    moving to it is a separate decision, not part of a behaviour-preserving transport swap."""
    if cafile := os.environ.get("SSL_CERT_FILE"):
        return ssl.create_default_context(cafile=cafile)
    if capath := os.environ.get("SSL_CERT_DIR"):
        return ssl.create_default_context(capath=capath)
    return ssl.create_default_context(cafile=certifi.where())


def live_transport() -> httpx2.AsyncHTTPTransport:
    """A real network transport on `tls_context`, for the entrypoints that wrap one in a
    capturing tee (the factory builds its own when no transport is injected)."""
    return httpx2.AsyncHTTPTransport(verify=tls_context())


def anthropic_client(
    api_key: str,
    *,
    transport: httpx2.AsyncBaseTransport | None = None,
    timeout: float = 120.0,
) -> anthropic.AsyncAnthropic:
    """The ONE place an Anthropic SDK client is built (W2.0): the daemon, the gated entrypoints and
    the tests all come through here, so the request shape cannot drift between them.

    - `max_retries=0` (D1b): the SDK never retries; the loop owns every retry and logs each attempt
      as its own ErrorEvent. It is also the paid smoke's hard one-call guard.
    - The wire is PINNED explicitly (W2.1b): `Authorization: Bearer <key>` and
      `anthropic-version: 2026-10-21`, with `x-api-key` and `anthropic-beta` omitted. Today the
      pins equal the SDK 2.6.0 defaults; they keep these four headers fixed if a later SDK changes
      its defaults (pinned by tests/test_brain_adapter.py). Fixtures recorded before W2.1b used
      `x-api-key` and 2023-06-01; they hold response bytes only, so they replay unchanged.
    - Explicit `api_key` and `base_url`: the SDK otherwise resolves credentials from the
      environment / profiles on disk, and `ANTHROPIC_BASE_URL` would redirect the request and the
      key.
    - `ANTHROPIC_CUSTOM_HEADERS` (W2.1): the SDK merges that variable into every request's headers
      (anthropic/_client.py `__init__`). Every name it lists gets an entry here, parsed the way the
      SDK parses it (lines split on newlines, the name before the first colon, stripped): a pinned
      name, in any spelling, gets its pinned value, and any other name is set to `omit`. So no
      value from the variable reaches the wire, and it cannot switch betas on. The residual: a
      listed name the SDK sets itself (the client-level defaults Accept, Content-Type, User-Agent,
      X-Stainless-Async and the X-Stainless-* platform headers, and the per-request X-Stainless
      timeout, read-timeout and retry-count headers) loses its value on the wire, dropped or
      downgraded to the httpx2 default, so the wire differs from the unset case; whether the API
      accepts a POST without Content-Type is unverified. Host, Content-Length, Connection and
      Accept-Encoding (httpx2 sets them per request), X-Stainless-Raw-Response and the pinned names
      keep their values (a listed spelling of a pinned name can become the header's name on the
      wire; the value stays pinned). A listed name that is not valid UTF-8 makes every request
      fail before it is sent, as it did before W2.1. A client `copy()` or `with_options()` keeps
      these entries but re-reads the variable, so a name or spelling added to it after the factory
      ran is not covered on the copy and can reach the wire, a second spelling of a pinned name
      included; src/ never copies the client.
    - No redirects: the SDK's default http client follows them, cross-origin, and on a 307 or 308
      would resend the paid POST body (httpx2 strips `Authorization` on a cross-origin redirect, so
      the Bearer key would not follow; an `x-api-key` would have). HEAD's httpx client never
      followed one, so a 3xx stays a fatal status error. The factory builds the http client itself
      (the SDK's keep-alive defaults, `follow_redirects=False`); callers inject only a `transport`
      (a capturing tee, a `MockTransport` in tests), so every caller gets the same client.
    - HEAD's trust store: the client verifies against `tls_context()` (certifi), not httpx2's
      system-store default.

    `default_headers` is typed `Mapping[str, str]`, but the SDK drops `omit`-valued headers at
    runtime (anthropic/_base_client.py `build_headers`), hence the one cast below; the wire test
    (tests/test_brain_adapter.py) pins the result."""
    pinned: dict[str, str | anthropic.Omit] = {
        "Authorization": f"Bearer {api_key}",
        "anthropic-version": _ANTHROPIC_VERSION,
        "x-api-key": anthropic.omit,
        "anthropic-beta": anthropic.omit,
    }
    # Every name ANTHROPIC_CUSTOM_HEADERS lists gets an entry of its own, in its own spelling: the
    # pinned value for a pinned name (any case, so a second spelling listed after the first cannot
    # win the case-insensitive fold), `omit` for any other. Omitting a pinned name instead would
    # drop our own key and send the request unauthenticated.
    by_lower = {name.lower(): value for name, value in pinned.items()}
    for line in os.environ.get("ANTHROPIC_CUSTOM_HEADERS", "").split("\n"):
        name, colon, _value = line.partition(":")
        if colon:
            pinned[name.strip()] = by_lower.get(name.strip().lower(), anthropic.omit)
    # `transport` is passed only when given: the SDK builds its keep-alive transport when the key
    # is absent, and `transport=None` would skip that.
    client_options: dict[str, Any] = {"follow_redirects": False, "verify": tls_context()}
    if transport is not None:
        client_options["transport"] = transport
    return anthropic.AsyncAnthropic(
        api_key=api_key,
        base_url=ANTHROPIC_BASE_URL,
        max_retries=0,
        timeout=timeout,
        http_client=anthropic.DefaultAsyncHttpxClient(**client_options),
        default_headers=cast("dict[str, str]", pinned),
    )
