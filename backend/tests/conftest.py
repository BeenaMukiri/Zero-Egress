"""Every test runs with the egress guard on, so any test (or library it uses)
that tries to reach the network fails loudly instead of leaking data."""

import pytest

from app.core import egress_guard


@pytest.fixture(autouse=True, scope="session")
def _block_egress():
    with egress_guard.egress_blocked():
        yield
