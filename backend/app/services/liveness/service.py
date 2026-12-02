"""Liveness stage: is a live person in front of the camera, not a photo or screen?

Challenge-response: the client captures one frame per requested pose. The
check passes when every frame shows one person, each pose matches what was
asked (a flat photo can't produce a real head turn, see ``pose.py``), and it is
the same person throughout and in the selfie used for face matching.

What this does NOT stop: someone swapping between several printed photos of
the applicant taken at different angles, a pre-recorded video that happens to
follow the random order, realistic 3-D masks, or real-time deepfakes. A
passive anti-spoofing model (texture/screen detection) would be the next layer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.models.liveness import LivenessResult, LivenessStepResult
from app.models.verification import Finding, Outcome
from app.services.face_match.service import FaceMatchService
from app.services.liveness.challenge import ChallengeError, ChallengeStore, Step
from app.services.liveness.pose import nose_offset_ratio
from app.services.verdict import decide, sort_findings

INSTRUCTIONS = {
    Step.look_straight: "Look straight at the camera",
    Step.turn_left: "Turn your head to your left",
    Step.turn_right: "Turn your head to your right",
}


@dataclass(frozen=True)
class LivenessPolicy:
    # Facing the camera: nose within this fraction of the eye distance from centre.
    straight_max: float = 0.10
    # Turned: at least this far. A tilted flat photo measured at most 0.084.
    # Textbook value for a ~30 degree turn; confirm with real captures.
    turn_min: float = 0.20
    # Identity: straight frames against the selfie (same session, should be high).
    straight_same_person: float = 0.45
    # Turned frames against the first frame: lower, since turning the head
    # lowers similarity even for the same person; a different person scores ~0.
    turned_same_person: float = 0.30


class LivenessService:
    def __init__(self, faces: FaceMatchService, challenges: ChallengeStore,
                 policy: LivenessPolicy | None = None) -> None:
        self.faces = faces
        self.challenges = challenges
        self.policy = policy or LivenessPolicy()

    def verify(self, challenge_id: str, frames: list[np.ndarray], *,
               reference: np.ndarray | None = None, mirrored: bool = False) -> LivenessResult:
        """Check one frame per challenge step. ``reference`` is the selfie used
        for face matching, if any: liveness then proves *that* person is live.
        ``mirrored``: frames are mirror images (as many front cameras preview).

        Raises ``FaceModelUnavailable`` if the face models are missing.
        """
        p = self.policy
        reasons: list[Finding] = []

        def add(code: str, outcome: Outcome, message: str) -> None:
            reasons.append(Finding(code=code, outcome=outcome, message=message))

        try:
            challenge = self.challenges.consume(challenge_id)
        except ChallengeError as exc:
            # A reused challenge is a replay attempt; unknown/expired just needs a new one.
            outcome = Outcome.rejected if exc.code == "already_used" else Outcome.retake
            add(f"liveness_challenge_{exc.code}", outcome, str(exc))
            return self._result(reasons, [])

        if len(frames) != len(challenge.steps):
            add("liveness_wrong_frame_count", Outcome.retake,
                f"Expected {len(challenge.steps)} photos (one per step), got {len(frames)}")
            return self._result(reasons, [])

        ref_embedding = None
        if reference is not None:
            ref = self.faces.find_applicant(reference, label="selfie")
            if ref.face is not None:
                ref_embedding = self.faces.embedder.embed(ref.image, ref.face)

        steps: list[LivenessStepResult] = []
        first_embedding = None
        for n, (step, frame) in enumerate(zip(challenge.steps, frames), start=1):
            applicant = self.faces.find_applicant(frame, label="liveness_frame")
            for f in applicant.findings:
                detail = f.message.split(": ", 1)[-1]  # drop the generic "Liveness frame:" prefix
                if f.code == "liveness_frame_multiple_faces":
                    # Usually the ID document still in view: its photo counts as a face.
                    detail = "more than one face in view. Put your ID document away and make sure only you are in frame."
                reasons.append(f.model_copy(update={"message": f"Photo {n}: {detail}"}))
            if applicant.face is None:
                steps.append(LivenessStepResult(step=step.value, pose_ok=False))
                continue

            ratio = nose_offset_ratio(applicant.face) * (-1 if mirrored else 1)
            if step == Step.look_straight:
                pose_ok = abs(ratio) <= p.straight_max
            elif step == Step.turn_left:
                pose_ok = ratio >= p.turn_min
            else:
                pose_ok = ratio <= -p.turn_min
            if not pose_ok:
                # The measured value is in the step results; the message says what to do.
                if step == Step.look_straight:
                    message = f"Photo {n}: you weren't looking straight at the camera. Face the camera directly."
                else:
                    side = "left" if step == Step.turn_left else "right"
                    message = (f"Photo {n}: your head didn't turn far enough to your {side}. "
                               f"Turn further when asked, about a quarter of the way to a side view.")
                add("liveness_pose_mismatch", Outcome.retake, message)

            embedding = self.faces.embedder.embed(applicant.image, applicant.face)
            if first_embedding is None:
                first_embedding = embedding
            # Straight frames are compared with the selfie (or the first frame);
            # turned frames with the first frame, at a lower threshold.
            if step == Step.look_straight:
                against, threshold = (ref_embedding if ref_embedding is not None else first_embedding,
                                      p.straight_same_person)
            else:
                against, threshold = first_embedding, p.turned_same_person
            similarity = round(float(np.dot(embedding, against)), 4)
            if similarity < threshold:
                add("liveness_different_person", Outcome.rejected,
                    f"Photo {n} shows a different person ({similarity:.2f})")

            steps.append(LivenessStepResult(step=step.value, nose_offset=round(ratio, 3),
                                            pose_ok=pose_ok, similarity_to_reference=similarity))

        return self._result(reasons, steps)

    @staticmethod
    def _result(reasons: list[Finding], steps: list[LivenessStepResult]) -> LivenessResult:
        reasons = sort_findings(reasons)
        return LivenessResult(decision=decide(reasons), reasons=reasons, steps=steps)
