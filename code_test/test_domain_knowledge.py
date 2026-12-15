"""Reference attachment across the three LLM paths; fake model and simulator."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from agent_core.domain_knowledge import load_reference_pack, reference_messages
from agent_core.exception_response import EXCEPTION_TOOL
from agent_core.jev_router import JevRoutingDecision
from agent_core.xplane_interaction import XPLANE_DOMAIN
from code_test import test_flight_task_semantics as fixtures


PACK_PATH = Path(__file__).resolve().parents[1] / "config/domain_knowledge/c172_systems.json"


class DomainKnowledgeTest(unittest.TestCase):
    setUp = fixtures.TaskSemanticsTest.setUp
    app = fixtures.TaskSemanticsTest.app

    def test_reference_pack_is_supplied_to_exception_planner_and_dialogue(self):
        app = self.app()
        pack = load_reference_pack(PACK_PATH)
        app.domain_knowledge = pack
        app.aircraft_profile = SimpleNamespace(profile_id=pack["profile_ids"][0])
        app.jev_router = SimpleNamespace(domain=XPLANE_DOMAIN)
        app._build_strategy_context = lambda: {}
        app._build_sop_prompt_section = lambda: ""

        raw = {"action": "advise", "notify": True, "reply": "Oil pressure warning is active.",
               "overlay": "Oil warning", "reason": "See oil_system", "evidence": ["Low pressure indication"], "policy": None}
        response = fixtures.response(raw, tool=True)
        response.choices[0].message.tool_calls[0].function.name = EXCEPTION_TOOL
        app.client.chat.completions.create.return_value = response
        app._request_exception_assessment(SimpleNamespace(semantic_context={}))
        self.assert_reference(app.client.chat.completions.create.call_args.kwargs["messages"], pack)

        keep = {"schema_version": 3, "update": "keep", "review_after_s": 60}
        app.client.chat.completions.create.return_value = fixtures.response(keep, tool=True)
        result = app._request_control_sequence(system="Plan", payload={"internal_review": True}, timeout_s=20)
        self.assertEqual(result, keep)
        self.assert_reference(app.client.chat.completions.create.call_args.kwargs["messages"], pack)

        messages = app._build_messages("What does this warning mean?", interaction_decision=JevRoutingDecision(
            "reasoning", domain=XPLANE_DOMAIN))
        self.assert_reference(messages, pack)
        logs = [c.args[0] for c in app._log_terminal.call_args_list if c.args[0].startswith("[domain_knowledge]")]
        purposes = {json.loads(line.split(" ", 1)[1])["purpose"] for line in logs}
        self.assertEqual(purposes, {"exception_assessment", "control_planner", "dialogue"})
        app.domain_knowledge = None
        self.assertEqual(app._domain_knowledge_messages("disabled"), [])
        self.assertEqual(reference_messages(pack, "different-aircraft"), [])

    def assert_reference(self, messages, pack):
        supplied = [m for m in messages if "\ndomain_reference=" in m["content"]]
        self.assertEqual(len(supplied), 1)
        self.assertEqual(json.loads(supplied[0]["content"].split("\ndomain_reference=", 1)[1]), pack)


if __name__ == "__main__":
    unittest.main()
