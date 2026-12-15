from __future__ import annotations

import os
from typing import Any

import httpx


TACTIC_INSTRUCTIONS = (
    "Select the currently applicable tactical objective from the strategy's alternatives. "
    "Use current measurements, recent trends, previous selection and actual execution outcomes. "
    "Summary v2 uses past-relative timestamps and timed extrema/segments; net delta can hide reversals. "
    "Unknown or incomplete trajectories do not establish temporal order or causality. "
    "The alternatives are conditional, not a fixed sequence. Resolve overlapping conditions "
    "using the strategy's ordered priorities. Continuous_constraints apply to EVERY selection. "
    "Long-term targets need not be reached immediately: follow the selected intent's intermediate "
    "objective and tradeoffs. Revisit or retain an intent as needed. A pending review does not "
    "suspend the task. Select complete only when completion_criteria is measured as satisfied "
    "and continuing maintenance is not required. Never treat inferred labels as authority over "
    "the user's task or measurements."
)
REVIEW_INSTRUCTIONS = (
    "Does the strategy need revision? Check replan_when against measured outcomes and "
    "execution_feedback. Not yet applied is not failed. Normal tactical transitions are not "
    "strategic failures; repeated review requests are not evidence. Persistent measured movement "
    "away from the goal can warrant revision even when the controller never selected the "
    "intended action: distinguish lack of execution from ineffective execution. Review does "
    "not cancel or replace the tactical selection. A nonzero target error or elapsed task time "
    "alone does not warrant revision. Distinguish ordinary unfinished progress from evidence of "
    "divergence, blockage or a newly unsupported requirement."
)


class JevClient:
    """Domain-independent TypeSafe transport and semantic strategy selection."""

    def __init__(self) -> None:
        self.api_key = os.getenv("TYPESAFE_API_KEY", "").strip()
        self.model = os.getenv("JEV_MODEL", "jev-latest").strip()
        self.timeout_s = float(os.getenv("JEV_TIMEOUT_S", "3.0"))
        self.endpoint = os.getenv("TYPESAFE_BASE_URL", "https://api.typesafe.ai").rstrip("/") + "/v1/systemone"
        self._http = httpx.Client(timeout=self.timeout_s)

    def configuration_error(self) -> str | None:
        return None if self.api_key else "missing_TYPESAFE_API_KEY"

    def choose_tactic(self, state: dict[str, Any], goal) -> dict[str, Any]:
        strategy = goal if isinstance(goal, dict) else goal.to_dict()
        criteria = {rule["id"]: {"when": rule["when"], "intent": rule["intent"]}
                    for rule in strategy["decision_rules"]}
        if strategy["stop_when_complete"]:
            criteria["complete"] = {"intent": "Finish the task.", "when": strategy["completion_criteria"]}
        return self.ask(state, {
            "tactic": {"type": "choice", "instructions": TACTIC_INSTRUCTIONS, "criteria": criteria},
            "review": {"type": "choice", "instructions": REVIEW_INSTRUCTIONS, "criteria": {
                "continue": "No revision condition is evidenced: ordinary progress, tactical adaptation or target maintenance within the current strategy.",
                "replan": "Specific measured evidence meets a replan_when condition, or a new requirement/failure cannot be addressed by this strategy."}},
        })

    def _choose(self, question: str, state: dict[str, Any], instructions: str, criteria: dict[str, Any]):
        return self.ask(state, {question: {"type": "choice", "instructions": instructions, "criteria": criteria}})

    def ask(self, state: dict[str, Any], questions: dict[str, Any]) -> dict[str, Any]:
        if self.configuration_error():
            raise ValueError(self.configuration_error())
        response = self._http.post(self.endpoint, headers={"Authorization": f"Bearer {self.api_key}"},
                                  json={"model": self.model, "state": state, "questions": questions})
        if response.status_code != 200:
            detail = response.text.replace(self.api_key, "[REDACTED]")[:600]
            raise RuntimeError(f"Jev HTTP {response.status_code}: {detail}")
        result = response.json()
        for question, spec in questions.items():
            answer = result.get("answers", {}).get(question, {})
            if answer.get("choice") not in spec["criteria"]:
                raise ValueError(f"Jev returned an unknown {question} candidate")
        return result

    def close(self) -> None:
        self._http.close()
