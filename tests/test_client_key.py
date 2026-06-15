"""Unit tests for client-key derivation (domain parsing + name normalization)."""

from __future__ import annotations

import pytest

from email_agent.enrich.client_key import (
    _client_key_from_domain,
    _normalize_name_key,
    domain_of,
)


@pytest.mark.parametrize(
    "email,expected",
    [
        ("alice@kelly.com", "kelly.com"),
        ("BOB@Ingenico.COM", "ingenico.com"),
        ("x@team.foo.co.uk", "team.foo.co.uk"),
        ("no-at-sign", None),
        ("trailing@", None),
        ("", None),
    ],
)
def test_domain_of(email, expected):
    assert domain_of(email) == expected


@pytest.mark.parametrize(
    "domain,expected",
    [
        ("kelly.com", "kelly"),
        ("ingenico.com", "ingenico"),
        ("mail.ingenico.com", "ingenico"),   # subdomain stripped
        ("foo.co.uk", "foo"),                # 2-level public suffix
        ("team.foo.co.uk", "foo"),
        ("localhost", "localhost"),          # single label, returned as-is
    ],
)
def test_client_key_from_domain(domain, expected):
    assert _client_key_from_domain(domain) == expected


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Ingenico Inc.", "ingenico"),       # legal suffix dropped
        ("Kelly Services", "kelly"),         # first meaningful token
        ("ACME", "acme"),
        ("Ltd", None),                       # only a legal suffix -> nothing
        ("", None),
        (None, None),
    ],
)
def test_normalize_name_key(name, expected):
    assert _normalize_name_key(name) == expected
