"""The firewall check script must tell a firewall block apart from traffic that got out."""

import importlib.util
import socket
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "infra" / "network-policies" / "verify_egress_block.py"
spec = importlib.util.spec_from_file_location("verify_egress_block", SCRIPT)
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


def fake_connect(error):
    def connect(address, timeout=None):
        if error is None:
            class Conn:
                def __enter__(self): return self
                def __exit__(self, *a): return False
            return Conn()
        raise error
    return connect


def win_error(code):
    exc = OSError(f"winerror {code}")
    exc.winerror = code
    return exc


def test_windows_firewall_block_detected(monkeypatch):
    monkeypatch.setattr(verify.socket, "create_connection", fake_connect(win_error(10013)))
    blocked, why = verify.check_outbound("192.168.1.1", 53)
    assert blocked is True and "firewall" in why


@pytest.mark.parametrize("error", [None, TimeoutError(), ConnectionRefusedError(10061, "refused")])
def test_anything_else_means_traffic_got_out(monkeypatch, error):
    # Connected, timed out or refused by the router: the packet left this computer.
    monkeypatch.setattr(verify.socket, "create_connection", fake_connect(error))
    blocked, why = verify.check_outbound("192.168.1.1", 53)
    assert blocked is False and "NOT blocked" in why


def test_loopback_check_uses_real_local_socket():
    # Loopback is allowed by the app's own guard, so this runs for real.
    assert verify.check_loopback() is True


def test_gateway_parsing_from_windows_route_table(monkeypatch):
    sample = ("IPv4 Route Table\n===\nActive Routes:\nNetwork Destination        Netmask          Gateway       Interface  Metric\n"
              "          0.0.0.0          0.0.0.0      192.168.1.1    192.168.1.20     25\n")

    class Result:
        stdout = sample

    monkeypatch.setattr(verify.sys, "platform", "win32")
    monkeypatch.setattr(verify.subprocess, "run", lambda *a, **k: Result())
    assert verify.default_gateway() == "192.168.1.1"
