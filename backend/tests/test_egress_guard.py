import socket

import pytest

from app.core.egress_guard import EgressBlockedError, is_installed, is_loopback_host

# 192.0.2.0/24 is TEST-NET-1 (RFC 5737): reserved and never routed, so these
# tests can't leak anything even if the guard were broken.
EXTERNAL_ADDR = ("192.0.2.1", 80)


@pytest.mark.parametrize(
    "host",
    ["127.0.0.1", "127.8.9.10", "::1", "[::1]", "::ffff:127.0.0.1", "localhost",
     "LOCALHOST", "localhost.", "api.localhost", b"127.0.0.1"],
)
def test_loopback_hosts_recognised(host):
    assert is_loopback_host(host)


@pytest.mark.parametrize(
    "host",
    ["192.0.2.1", "10.0.0.1", "8.8.8.8", "2001:db8::1", "::ffff:8.8.8.8",
     "example.com", "localhost.example.com", "", None],
)
def test_external_hosts_rejected(host):
    assert not is_loopback_host(host)


def test_guard_is_on_during_tests():
    assert is_installed()


def test_tcp_connect_to_external_ip_blocked():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        with pytest.raises(EgressBlockedError):
            s.connect(EXTERNAL_ADDR)
        with pytest.raises(EgressBlockedError):
            s.connect_ex(EXTERNAL_ADDR)


def test_udp_sendto_external_ip_blocked():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        with pytest.raises(EgressBlockedError):
            s.sendto(b"x", EXTERNAL_ADDR)
        with pytest.raises(EgressBlockedError):
            s.sendto(b"x", 0, EXTERNAL_ADDR)


def test_dns_lookup_blocked():
    with pytest.raises(EgressBlockedError):
        socket.getaddrinfo("egress-test.invalid", 443)


def test_create_connection_blocked():
    with pytest.raises(EgressBlockedError):
        socket.create_connection(EXTERNAL_ADDR, timeout=1)


def test_loopback_connection_allowed():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            conn, _ = server.accept()
            conn.close()


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "[::]", b"0.0.0.0"])
def test_wildcard_bind_lookup_allowed(host):
    # A server listening on every interface (as in a container) resolves these.
    assert socket.getaddrinfo(host, 8000, type=socket.SOCK_STREAM)


def test_connect_to_wildcard_address_still_blocked():
    # On Linux, connecting to 0.0.0.0 reaches the host itself; it isn't a
    # loopback address, so the guard refuses it like any other.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        with pytest.raises(EgressBlockedError):
            s.connect(("0.0.0.0", 80))
