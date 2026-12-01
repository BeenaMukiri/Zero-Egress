"""Turning findings into a decision. Shared by every verification stage."""

from __future__ import annotations

from collections.abc import Iterable

from app.models.verification import Decision, Finding, Outcome

_SEVERITY_ORDER = [Outcome.rejected, Outcome.retake, Outcome.review, Outcome.info]
_DECISION_ORDER = [Decision.rejected, Decision.retake, Decision.review, Decision.approved]


def sort_findings(findings: Iterable[Finding]) -> list[Finding]:
    """Most severe first; original order kept within the same severity."""
    return sorted(findings, key=lambda f: _SEVERITY_ORDER.index(f.outcome))


def decide(findings: Iterable[Finding]) -> Decision:
    """The most severe finding decides: rejected > retake > review > approved."""
    outcomes = {f.outcome for f in findings}
    for outcome, decision in [(Outcome.rejected, Decision.rejected), (Outcome.retake, Decision.retake),
                              (Outcome.review, Decision.review)]:
        if outcome in outcomes:
            return decision
    return Decision.approved


def most_severe(*decisions: Decision) -> Decision:
    return min(decisions, key=_DECISION_ORDER.index)
