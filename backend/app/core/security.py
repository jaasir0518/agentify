"""Cryptographic helpers for API key authentication and SSRF-safe webhook validation."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import re
import secrets
from urllib.parse import urlsplit

from app.core.config import get_settings

API_KEY_PREFIX: str = "agf_"
API_KEY_NUM_BYTES: int = 32  # 256 bits of CSPRNG entropy via secrets.token_urlsafe(32)
API_KEY_MIN_SUFFIX_LENGTH: int = 16
API_KEY_MAX_SUFFIX_LENGTH: int = 124
MAX_WEBHOOK_URL_LENGTH: int = 2048

_API_KEY_PATTERN = re.compile(
    rf"^{re.escape(API_KEY_PREFIX)}[A-Za-z0-9_-]{{{API_KEY_MIN_SUFFIX_LENGTH},{API_KEY_MAX_SUFFIX_LENGTH}}}$"
)
_DNS_LABEL_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_HEX_LITERAL_PATTERN = re.compile(r"^0[xX][0-9a-fA-F]+$")
_DIGITS_ONLY_PATTERN = re.compile(r"^[0-9]+$")

# Precomputed SHA-256 digest used for dummy constant-time comparisons.
_DUMMY_API_KEY_HASH: str = hashlib.sha256(b"agf_dummy_constant_time_sentinel").hexdigest()

_BLOCKED_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
        "instance-data.ec2.internal",
    }
)

_BLOCKED_HOSTNAME_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".internal",
    ".localdomain",
)

_BLOCKED_IPV4_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.IPv4Network("0.0.0.0/8"),          # Current network / unspecified
    ipaddress.IPv4Network("10.0.0.0/8"),         # RFC 1918 private
    ipaddress.IPv4Network("100.64.0.0/10"),      # RFC 6598 CGNAT / shared address space
    ipaddress.IPv4Network("127.0.0.0/8"),        # Loopback
    ipaddress.IPv4Network("169.254.0.0/16"),     # Link-local & cloud metadata (169.254.169.254)
    ipaddress.IPv4Network("172.16.0.0/12"),      # RFC 1918 private
    ipaddress.IPv4Network("192.0.0.0/24"),       # IETF protocol assignments
    ipaddress.IPv4Network("192.0.2.0/24"),       # TEST-NET-1
    ipaddress.IPv4Network("192.168.0.0/16"),     # RFC 1918 private
    ipaddress.IPv4Network("198.18.0.0/15"),      # Benchmarking
    ipaddress.IPv4Network("198.51.100.0/24"),    # TEST-NET-2
    ipaddress.IPv4Network("203.0.113.0/24"),     # TEST-NET-3
    ipaddress.IPv4Network("224.0.0.0/4"),        # Multicast
    ipaddress.IPv4Network("240.0.0.0/4"),        # Reserved / broadcast
)

_BLOCKED_IPV6_NETWORKS: tuple[ipaddress.IPv6Network, ...] = (
    ipaddress.IPv6Network("::/128"),             # Unspecified
    ipaddress.IPv6Network("::1/128"),            # Loopback
    ipaddress.IPv6Network("::ffff:0:0/96"),      # IPv4-mapped IPv6
    ipaddress.IPv6Network("64:ff9b::/96"),       # NAT64 well-known prefix
    ipaddress.IPv6Network("64:ff9b:1::/48"),     # NAT64 local-use prefix
    ipaddress.IPv6Network("100::/64"),           # Discard-only
    ipaddress.IPv6Network("2001:db8::/32"),      # Documentation
    ipaddress.IPv6Network("fc00::/7"),           # Unique local (ULA)
    ipaddress.IPv6Network("fe80::/10"),          # Link-local
    ipaddress.IPv6Network("ff00::/8"),           # Multicast
)


def generate_api_key() -> str:
    """Generate a high-entropy API key with the platform prefix.

    Uses ``secrets.token_urlsafe(32)`` to provide 256 bits of cryptographic entropy.
    The returned plaintext key must only be shown once to the caller and never stored
    or logged in plaintext.
    """
    return f"{API_KEY_PREFIX}{secrets.token_urlsafe(API_KEY_NUM_BYTES)}"


def hash_api_key(api_key: str) -> str:
    """Return the lowercase 64-character SHA-256 hex digest of a UTF-8 API key.

    SHA-256 is appropriate here because generated API keys have 256 bits of random
    entropy (unlike low-entropy user passwords) and require deterministic indexed lookup.
    """
    if not isinstance(api_key, str) or not api_key:
        raise ValueError("API key must be a non-empty string.")
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def verify_api_key_hash(api_key: str, expected_hash: str) -> bool:
    """Verify a plaintext API key against a stored SHA-256 hex digest in constant time."""
    if not isinstance(api_key, str) or not isinstance(expected_hash, str):
        return False
    if not api_key or not expected_hash:
        hmac.compare_digest(
            _DUMMY_API_KEY_HASH.encode("utf-8"),
            _DUMMY_API_KEY_HASH.encode("utf-8"),
        )
        return False
    computed_hash = hash_api_key(api_key)
    # Encode both strings as UTF-8 bytes so hmac.compare_digest handles any
    # unexpected non-ASCII input safely without raising TypeError.
    return hmac.compare_digest(
        computed_hash.encode("utf-8"),
        expected_hash.encode("utf-8"),
    )


def is_valid_api_key_format(api_key: str) -> bool:
    """Check whether an API key has the expected prefix, length, and URL-safe alphabet."""
    if not isinstance(api_key, str) or not api_key:
        return False
    return bool(_API_KEY_PATTERN.fullmatch(api_key))


def _contains_control_chars(value: str) -> bool:
    """Return True if value contains ASCII C0/DEL or C1 control characters."""
    return any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in value)


def _is_disallowed_ipv4(ip: ipaddress.IPv4Address) -> bool:
    """Return True if an IPv4 address is non-global or belongs to any blocked range."""
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    ):
        return True
    return any(ip in network for network in _BLOCKED_IPV4_NETWORKS)


def _is_disallowed_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IPv4 or IPv6 address (or embedded IPv4) is disallowed for webhooks."""
    if isinstance(ip, ipaddress.IPv4Address):
        return _is_disallowed_ipv4(ip)

    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or ip.is_site_local
        or not ip.is_global
    ):
        return True

    if any(ip in network for network in _BLOCKED_IPV6_NETWORKS):
        return True

    if ip.ipv4_mapped is not None and _is_disallowed_ipv4(ip.ipv4_mapped):
        return True
    if ip.sixtofour is not None and _is_disallowed_ipv4(ip.sixtofour):
        return True
    if ip.teredo is not None:
        teredo_server, teredo_client = ip.teredo
        if _is_disallowed_ipv4(teredo_server) or _is_disallowed_ipv4(teredo_client):
            return True

    return False


def _parse_obfuscated_ipv4(host: str) -> ipaddress.IPv4Address | None:
    """Parse standard, shorthand, decimal, hex, or octal IPv4 literals without DNS calls.

    Examples handled: ``127.0.0.1``, ``127.1``, ``2130706433``, ``0x7f000001``,
    ``0177.0.0.1``, ``017700000001``, ``0x7f.1``.
    Returns ``None`` if the hostname is not an IPv4 numeric form; raises ``ValueError``
    for malformed all-numeric/octal/hex IPv4-like forms.
    """
    parts = host.split(".")
    if not parts or len(parts) > 4 or any(not part for part in parts):
        return None

    parsed_parts: list[int] = []
    for part in parts:
        if _HEX_LITERAL_PATTERN.fullmatch(part):
            parsed_parts.append(int(part, 16))
        elif _DIGITS_ONLY_PATTERN.fullmatch(part):
            if len(part) > 1 and part.startswith("0"):
                # Octal notation (e.g. 0177.0.0.1); reject invalid octal digits like 0178.
                if any(ch not in "01234567" for ch in part):
                    raise ValueError("Webhook URL hostname contains an invalid numeric IPv4 literal.")
                parsed_parts.append(int(part, 8))
            else:
                parsed_parts.append(int(part, 10))
        else:
            return None

    num_parts = len(parsed_parts)
    if num_parts == 1:
        value = parsed_parts[0]
        if not (0 <= value <= 0xFFFFFFFF):
            raise ValueError("Webhook URL hostname contains an out-of-range numeric IPv4 literal.")
        return ipaddress.IPv4Address(value)

    if num_parts == 2:
        p0, p1 = parsed_parts
        if not (0 <= p0 <= 0xFF and 0 <= p1 <= 0xFFFFFF):
            raise ValueError("Webhook URL hostname contains an out-of-range numeric IPv4 literal.")
        return ipaddress.IPv4Address((p0 << 24) | p1)

    if num_parts == 3:
        p0, p1, p2 = parsed_parts
        if not (0 <= p0 <= 0xFF and 0 <= p1 <= 0xFF and 0 <= p2 <= 0xFFFF):
            raise ValueError("Webhook URL hostname contains an out-of-range numeric IPv4 literal.")
        return ipaddress.IPv4Address((p0 << 24) | (p1 << 16) | p2)

    p0, p1, p2, p3 = parsed_parts
    if not all(0 <= octet <= 0xFF for octet in (p0, p1, p2, p3)):
        raise ValueError("Webhook URL hostname contains an out-of-range IPv4 literal.")
    return ipaddress.IPv4Address((p0 << 24) | (p1 << 16) | (p2 << 8) | p3)


def _validate_port(netloc: str, parsed_port: int | None) -> None:
    """Validate optional port component in netloc, rejecting empty or out-of-range ports."""
    if netloc.startswith("["):
        closing_idx = netloc.find("]")
        if closing_idx == -1:
            raise ValueError("Webhook URL contains an unclosed IPv6 bracket.")
        remainder = netloc[closing_idx + 1 :]
    else:
        _, _, remainder = netloc.partition(":")
        if ":" in netloc:
            remainder = ":" + remainder
        else:
            remainder = ""

    if remainder:
        if not remainder.startswith(":"):
            raise ValueError("Webhook URL contains an invalid host/port format.")
        port_str = remainder[1:]
        if not port_str or not _DIGITS_ONLY_PATTERN.fullmatch(port_str):
            raise ValueError("Webhook URL contains an invalid port.")

    if parsed_port is not None and not (1 <= parsed_port <= 65535):
        raise ValueError("Webhook URL port must be between 1 and 65535.")


def validate_webhook_url(url: str, *, allow_http: bool | None = None) -> str:
    """Validate a webhook URL statically against SSRF and malformed-input attacks.

    This validator performs purely syntactic, policy, and IP-range validation and
    NEVER performs DNS lookups or outbound network requests during agent registration.

    Security note for Phase 6 (Webhook Delivery):
        Static registration-time validation cannot prevent DNS rebinding or domains
        whose DNS records later resolve to private/internal IP addresses. Phase 6
        webhook delivery MUST resolve DNS and re-validate every destination IP address
        immediately before opening the outbound connection, enforce strict connect/read
        timeouts, and disable or re-validate HTTP redirects on every hop.

    Args:
        url: Candidate webhook URL supplied by the caller.
        allow_http: Explicit override for HTTP scheme allowance.
            - ``True``: permit ``http://`` (all SSRF host/IP checks still apply).
            - ``False``: require ``https://``.
            - ``None``: require ``https://`` unless ``settings.app_env.lower() == "development"``
              AND ``settings.allow_insecure_http_webhooks is True``.

    Returns:
        The cleaned webhook URL string with outer whitespace removed.

    Raises:
        ValueError: If the URL violates syntax, scheme policy, or SSRF protections.
    """
    if not isinstance(url, str):
        raise ValueError("Webhook URL must be a string.")

    # Reject ASCII/Unicode control characters (including CR, LF, TAB, NUL) before stripping
    # so trailing header-injection payloads like "https://example.com\r\n" are rejected.
    if _contains_control_chars(url):
        raise ValueError("Webhook URL must not contain control characters.")

    cleaned = url.strip()
    if not cleaned:
        raise ValueError("Webhook URL must not be empty.")
    if len(cleaned) > MAX_WEBHOOK_URL_LENGTH:
        raise ValueError(f"Webhook URL must not exceed {MAX_WEBHOOK_URL_LENGTH} characters.")
    if any(ch.isspace() for ch in cleaned):
        raise ValueError("Webhook URL must not contain whitespace.")

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError("Webhook URL must use the 'https' scheme (or 'http' only when explicitly permitted).")

    if scheme == "http":
        if allow_http is True:
            http_permitted = True
        elif allow_http is False:
            http_permitted = False
        else:
            settings = get_settings()
            http_permitted = (
                settings.app_env.lower() == "development"
                and settings.allow_insecure_http_webhooks is True
            )
        if not http_permitted:
            raise ValueError("Webhook URL must use HTTPS.")

    if not parsed.netloc:
        raise ValueError("Webhook URL must include a valid hostname.")

    # Reject backslashes in authority to prevent parser-differential SSRF bypasses.
    if "\\" in parsed.netloc:
        raise ValueError("Webhook URL hostname must not contain backslashes.")

    # Reject embedded credentials including empty-userinfo forms like "https://@example.com".
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("Webhook URL must not contain embedded credentials.")

    try:
        parsed_port = parsed.port
    except ValueError as exc:
        raise ValueError("Webhook URL contains an invalid port.") from exc
    _validate_port(parsed.netloc, parsed_port)

    raw_hostname = parsed.hostname
    if not raw_hostname:
        raise ValueError("Webhook URL must include a valid hostname.")

    # Reject scoped IPv6 zone identifiers (e.g. fe80::1%eth0 or fe80::1%25eth0).
    if "%" in raw_hostname:
        raise ValueError("Webhook URL hostname must not contain a zone identifier.")

    hostname = raw_hostname.lower()
    is_bracketed_ipv6 = parsed.netloc.startswith("[")

    if is_bracketed_ipv6:
        try:
            ip_obj = ipaddress.ip_address(hostname)
        except ValueError as exc:
            raise ValueError("Webhook URL contains an invalid IPv6 address.") from exc
        if _is_disallowed_ip(ip_obj):
            raise ValueError("Webhook URL must not target private, loopback, link-local, or reserved IP addresses.")
        return cleaned

    # Reject trailing double dots or leading dots (e.g. "localhost..", ".example.com").
    if hostname.startswith(".") or ".." in hostname:
        raise ValueError("Webhook URL contains an invalid hostname.")

    # Strip a single trailing DNS root dot for canonical comparison.
    canonical_host = hostname[:-1] if hostname.endswith(".") else hostname
    if not canonical_host:
        raise ValueError("Webhook URL must include a valid hostname.")

    # Normalize Unicode hostnames via IDNA (punycode) so fullwidth digits/dots
    # (e.g. "１２７.０.０.１") are canonicalized before IP and blocklist checks.
    try:
        ascii_host = canonical_host.encode("idna").decode("ascii").lower()
    except UnicodeError as exc:
        raise ValueError("Webhook URL contains an invalid internationalized hostname.") from exc

    if ascii_host.endswith("."):
        ascii_host = ascii_host[:-1]
    if not ascii_host or ascii_host.startswith(".") or ".." in ascii_host:
        raise ValueError("Webhook URL contains an invalid hostname.")

    # Check blocked local/internal/metadata hostnames and suffixes.
    if ascii_host in _BLOCKED_HOSTNAMES or ascii_host.endswith(_BLOCKED_HOSTNAME_SUFFIXES):
        raise ValueError("Webhook URL must not target localhost, local, internal, or metadata hostnames.")

    # Check standard IPv4/IPv6 literals first.
    try:
        ip_obj = ipaddress.ip_address(ascii_host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if _is_disallowed_ip(ip_obj):
            raise ValueError("Webhook URL must not target private, loopback, link-local, or reserved IP addresses.")
        return cleaned

    # Check obfuscated numeric/hex/octal/shorthand IPv4 literals (e.g. 2130706433, 0x7f000001, 0177.0.0.1).
    obfuscated_ip = _parse_obfuscated_ipv4(ascii_host)
    if obfuscated_ip is not None:
        if _is_disallowed_ipv4(obfuscated_ip):
            raise ValueError("Webhook URL must not target private, loopback, link-local, or reserved IP addresses.")
        return cleaned

    # Validate remaining hostname as a multi-label DNS domain name.
    labels = ascii_host.split(".")
    if len(labels) < 2:
        raise ValueError("Webhook URL must use a fully qualified public domain name or public IP address.")

    if any(not _DNS_LABEL_PATTERN.fullmatch(label) for label in labels):
        raise ValueError("Webhook URL contains an invalid hostname.")

    # RFC 3696 / ICANN: top-level domain labels cannot be all-numeric.
    if _DIGITS_ONLY_PATTERN.fullmatch(labels[-1]):
        raise ValueError("Webhook URL contains an invalid top-level domain.")

    return cleaned
