"""In-process egress guard.

Blocks outbound network activity from this Python process: socket connects,
UDP sends and DNS lookups to anything that isn't loopback. Local connections
(127.0.0.0/8, ::1, localhost) and non-IP sockets (e.g. Unix sockets) are allowed.

This is the first layer of defence and mainly catches mistakes early, e.g. a
library that quietly downloads a model or sends telemetry. It is NOT a complete
sandbox: native extensions, subprocesses, and asyncio's Windows proactor
connecting to a literal IP address can bypass it. The host/container network
policy in ``infra/network-policies/`` is the real backstop.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Iterator
from contextlib import contextmanager

LOOPBACK_HOSTNAMES = frozenset(
    {"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"}
)
_IP_FAMILIES = (socket.AF_INET, socket.AF_INET6)

_original_connect = socket.socket.connect
_original_connect_ex = socket.socket.connect_ex
_original_sendto = socket.socket.sendto
_original_getaddrinfo = socket.getaddrinfo

_installed = False


class EgressBlockedError(OSError):
    """Raised when code tries to reach a non-loopback network address."""


def is_loopback_host(host: str | bytes | None) -> bool:
    """Return True if ``host`` is a loopback hostname or IP address."""
    if host is None:
        return False
    if isinstance(host, bytes):
        host = host.decode("ascii", errors="replace")
    host = host.strip().strip("[]").lower().rstrip(".")
    if host in LOOPBACK_HOSTNAMES or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host.split("%", 1)[0])  # drop IPv6 zone id
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_loopback


def _check(sock: socket.socket, address: object) -> None:
    if sock.family not in _IP_FAMILIES:
        return
    host = address[0] if isinstance(address, tuple) and address else address
    if not is_loopback_host(host):  # type: ignore[arg-type]
        raise EgressBlockedError(f"Zero-egress: blocked connection to {address!r}")


def _guarded_connect(self: socket.socket, address):  # type: ignore[no-untyped-def]
    _check(self, address)
    return _original_connect(self, address)


def _guarded_connect_ex(self: socket.socket, address):  # type: ignore[no-untyped-def]
    _check(self, address)
    return _original_connect_ex(self, address)


def _guarded_sendto(self: socket.socket, data, *args):  # type: ignore[no-untyped-def]
    # sendto(data, address) or sendto(data, flags, address)
    if args:
        _check(self, args[-1])
    return _original_sendto(self, data, *args)


def is_wildcard_host(host: str | bytes | None) -> bool:
    """Return True for the "all interfaces" bind addresses (0.0.0.0, ::)."""
    if isinstance(host, bytes):
        host = host.decode("ascii", errors="replace")
    if not isinstance(host, str):
        return False
    try:
        return ipaddress.ip_address(host.strip().strip("[]")).is_unspecified
    except ValueError:
        return False


def _guarded_getaddrinfo(host, *args, **kwargs):  # type: ignore[no-untyped-def]
    # host=None means a local/passive lookup (e.g. binding a server socket).
    # 0.0.0.0 / :: are literal bind addresses (a server listening on every
    # interface, as in a container): resolving them sends nothing anywhere.
    # Connecting to them is still blocked by _check.
    if host is not None and not is_loopback_host(host) and not is_wildcard_host(host):
        raise EgressBlockedError(f"Zero-egress: blocked DNS lookup for {host!r}")
    return _original_getaddrinfo(host, *args, **kwargs)


def install() -> None:
    """Start blocking non-loopback network access. Safe to call more than once."""
    global _installed
    socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign]
    socket.socket.sendto = _guarded_sendto  # type: ignore[method-assign]
    socket.getaddrinfo = _guarded_getaddrinfo
    _installed = True


def uninstall() -> None:
    """Restore the original socket functions."""
    global _installed
    socket.socket.connect = _original_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = _original_connect_ex  # type: ignore[method-assign]
    socket.socket.sendto = _original_sendto  # type: ignore[method-assign]
    socket.getaddrinfo = _original_getaddrinfo
    _installed = False


def is_installed() -> bool:
    return _installed


@contextmanager
def egress_blocked() -> Iterator[None]:
    """Block egress inside a ``with`` block, restoring the previous state after."""
    was_installed = _installed
    install()
    try:
        yield
    finally:
        if not was_installed:
            uninstall()
