"""Check that the operating-system firewall blocks outbound traffic from this Python.

Run it with the same Python that runs the server:
    python infra/network-policies/verify_egress_block.py

It deliberately does NOT use the app's in-process egress guard: the point is to
test the firewall layer underneath it.

No internet contact: the outbound test connects to your own router (the default
gateway on the local network). A firewall block is reported by Windows as error
10013 (WSAEACCES) before any packet leaves the machine. Anything else (connected,
refused, timed out) means the packet was allowed out.

Exit code 0: blocked as expected. 1: NOT blocked. 2: couldn't test.
"""

from __future__ import annotations

import argparse
import re
import socket
import subprocess
import sys

WSAEACCES = 10013  # "forbidden by its access permissions": Windows Firewall block
LINUX_BLOCK_ERRNOS = {1, 13}  # EPERM / EACCES: nftables/iptables reject from the local host


def default_gateway() -> str | None:
    """The router's IPv4 address, from the local routing table (no network access)."""
    try:
        if sys.platform == "win32":
            out = subprocess.run(["route", "print", "-4", "0.0.0.0"], capture_output=True, text=True,
                                 timeout=10).stdout
            match = re.search(r"^\s*0\.0\.0\.0\s+0\.0\.0\.0\s+(\d+\.\d+\.\d+\.\d+)", out, re.M)
        else:
            out = subprocess.run(["ip", "-4", "route", "show", "default"], capture_output=True, text=True,
                                 timeout=10).stdout
            match = re.search(r"default via (\d+\.\d+\.\d+\.\d+)", out)
    except (OSError, subprocess.SubprocessError):
        return None
    return match.group(1) if match else None


def check_loopback() -> bool:
    """The capture page needs 127.0.0.1 to keep working."""
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        try:
            with socket.create_connection(server.getsockname(), timeout=3):
                return True
        except OSError:
            return False


def check_outbound(host: str, port: int) -> tuple[bool | None, str]:
    """Returns (blocked, explanation). blocked=None if the result is inconclusive."""
    try:
        with socket.create_connection((host, port), timeout=5):
            return False, "connection succeeded: traffic is NOT blocked"
    except OSError as exc:
        code = getattr(exc, "winerror", None) or exc.errno
        if code == WSAEACCES or (sys.platform != "win32" and code in LINUX_BLOCK_ERRNOS):
            return True, f"refused by the local firewall (error {code})"
        if isinstance(exc, (TimeoutError, socket.timeout)):
            return False, "timed out: the packet left this computer, so it is NOT blocked"
        return False, f"{exc.__class__.__name__} (error {code}): the packet left this computer, so it is NOT blocked"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", help="host:port to try instead of the router (keep it on your local network)")
    args = parser.parse_args()

    print(f"Python under test: {sys.executable}")

    loopback_ok = check_loopback()
    print(f"Loopback 127.0.0.1:  {'OK, still allowed' if loopback_ok else 'BLOCKED (the capture page would break)'}")

    if args.target:
        host, _, port = args.target.rpartition(":")
        target = (host, int(port))
    else:
        gateway = default_gateway()
        if gateway is None:
            print("Outbound:            couldn't find the router address; use --target host:port")
            return 2
        target = (gateway, 53)  # most home routers answer DNS on port 53

    blocked, why = check_outbound(*target)
    print(f"Outbound {target[0]}:{target[1]}:  {why}")

    if blocked and loopback_ok:
        print("\nResult: outbound traffic is blocked by the firewall. Zero egress has its second layer.")
        return 0
    if blocked is False:
        print("\nResult: NOT blocked. Install the rules (infra/network-policies/windows-firewall.ps1) "
              "and run this with the same Python as the server.")
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
