"""Every test runs with the egress guard on, so any test (or library it uses)
that tries to reach the network fails loudly instead of leaking data.

Tests also write the audit log to a temporary file, never to the real
logs/audit.jsonl."""

import pytest

from app.core import egress_guard


@pytest.fixture(autouse=True, scope="session")
def _block_egress():
    with egress_guard.egress_blocked():
        yield


@pytest.fixture(autouse=True, scope="session")
def _temporary_audit_log(tmp_path_factory):
    from app.api.verify import get_audit_log

    mp = pytest.MonkeyPatch()
    mp.setenv("AUDIT_LOG_PATH", str(tmp_path_factory.mktemp("audit") / "audit.jsonl"))
    get_audit_log.cache_clear()
    yield
    mp.undo()
    get_audit_log.cache_clear()
