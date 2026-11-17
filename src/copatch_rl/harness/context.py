"""Separate role contexts with version-bound public observations."""

import json
from dataclasses import dataclass, field

from copatch_rl.agents.prompts import prompt
from copatch_rl.contracts import Message, Observation, PublicTaskSpec, Role


@dataclass
class Context:
    public_task: PublicTaskSpec
    max_chars: int = 24000
    history: list[dict] = field(default_factory=list)

    def add(self, action: dict, observation: Observation, event_id: str) -> None:
        self.history.append(
            {"action": action, "observation": observation.model_dump(mode="json"), "id": event_id}
        )

    def main_view(
        self, code_hash: str, budget: dict, *, single: bool = False
    ) -> tuple[list[Message], list[str]]:
        messages = [
            Message(
                role="system", content=prompt(Role.CODER if single else Role.MAIN, single=single)
            ),
            Message(role="user", content=self.public_task.model_dump_json()),
            Message(
                role="user", content=json.dumps({"current_code_hash": code_hash, "budget": budget})
            ),
        ]
        remaining = self.max_chars - sum(len(m.content) for m in messages)
        if remaining < 0:
            raise ValueError("public task exceeds context limit")
        chosen = []
        # Previous code versions remain in the event log, not current model evidence.
        for entry in reversed(self.history):
            if entry["observation"]["code_hash"] != code_hash:
                continue
            text = json.dumps({"action": entry["action"], "observation": entry["observation"]})
            if len(text) > remaining:
                break
            remaining -= len(text)
            chosen.append((Message(role="user", content=text), entry["id"]))
        chosen.reverse()
        return messages + [m for m, _ in chosen], [event for _, event in chosen]

    def sub_view(
        self, role: Role, instruction: dict, files: dict[str, str], code_hash: str
    ) -> list[Message]:
        payload = {
            "task": self.public_task.model_dump(mode="json"),
            "instruction": instruction,
            "files": files,
            "code_hash": code_hash,
            "public_evidence": [],
        }
        content = json.dumps(payload, ensure_ascii=False)
        if len(content) + len(prompt(role)) > self.max_chars:
            raise ValueError("Sub context exceeds configured limit")
        # Each delegated call gets a fresh context, with public evidence explicitly
        # bound to this source version. No Main hidden state or sibling chat leaks.
        for entry in reversed(self.history):
            if entry["observation"]["code_hash"] != code_hash:
                continue
            payload["public_evidence"].insert(0, entry)
            candidate = json.dumps(payload, ensure_ascii=False)
            if len(candidate) + len(prompt(role)) > self.max_chars:
                payload["public_evidence"].pop(0)
                break
            content = candidate
        return [Message(role="system", content=prompt(role)), Message(role="user", content=content)]
