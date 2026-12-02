"""Liveness challenges: a random, single-use, short-lived sequence of head poses.

Randomness stops an attacker from preparing frames in advance; single use
stops a recorded successful attempt from being replayed; expiry limits how long
an attacker has to produce matching frames.

The store is in memory, so it only works with a single server process. Running
several workers needs a shared store (a local database, never a cloud service).
"""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass
from enum import Enum


class Step(str, Enum):
    look_straight = "look_straight"
    turn_left = "turn_left"  # the person's own left
    turn_right = "turn_right"


@dataclass(frozen=True)
class Challenge:
    id: str
    steps: tuple[Step, ...]
    expires_at: float  # time.time() seconds


class ChallengeError(Exception):
    """The challenge can't be used. ``code`` says why."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code  # "unknown", "expired" or "already_used"


class ChallengeStore:
    def __init__(self, ttl_seconds: float = 120, clock=time.time) -> None:
        self.ttl = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._open: dict[str, Challenge] = {}
        self._used: dict[str, float] = {}  # id -> when it would have expired

    def create(self) -> Challenge:
        rng = secrets.SystemRandom()
        turns = [Step.turn_left, Step.turn_right]
        rng.shuffle(turns)
        # Start straight (that frame is compared with the selfie), then both
        # turns in random order, then straight again so a frame sequence can't
        # be reused by simply reordering it.
        challenge = Challenge(
            id=secrets.token_urlsafe(16),
            steps=(Step.look_straight, *turns, Step.look_straight),
            expires_at=self._clock() + self.ttl,
        )
        with self._lock:
            self._purge()
            self._open[challenge.id] = challenge
        return challenge

    def consume(self, challenge_id: str) -> Challenge:
        """Take a challenge for verification. It can't be used again, pass or fail."""
        with self._lock:
            self._purge()
            if challenge_id in self._used:
                raise ChallengeError("already_used", "This liveness challenge has already been used")
            challenge = self._open.pop(challenge_id, None)
            if challenge is None:
                raise ChallengeError("unknown", "Unknown or expired liveness challenge")
            self._used[challenge_id] = challenge.expires_at
            if challenge.expires_at < self._clock():
                raise ChallengeError("expired", "The liveness challenge has expired")
            return challenge

    def _purge(self) -> None:
        now = self._clock()
        # Keep expired-but-unused challenges briefly so "expired" can be reported
        # instead of "unknown"; forget used ids once they could no longer be valid.
        for cid in [c for c, ch in self._open.items() if ch.expires_at + self.ttl < now]:
            del self._open[cid]
        for cid in [c for c, exp in self._used.items() if exp + self.ttl < now]:
            del self._used[cid]
