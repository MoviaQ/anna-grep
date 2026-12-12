"""Agent-wyrocznia: sprawdzian harnessu, nie system do porównań.

Zna wzorzec zadania. W pierwszej turze czyta regiony wzorca (najwyżej tyle, ile pozwala
budżet wywołań), w drugiej zwraca je przez `finish`. Na prawdziwych zadaniach musi dać
F1 plików i linii równe 1 tam, gdzie wszystkie regiony zmieściły się w budżecie wywołań,
a miary D-014 muszą pokazać plik wzorca w turze 1. Inaczej pętla, logi albo punktacja
mają błąd.
"""

from __future__ import annotations

import json
from typing import Any

from anna_grep.agent.loop import AssistantTurn, ToolCall, ToolChoice
from anna_grep.harness.scoring import GoldTask, oracle_answer


class OraclePolicy:
    def __init__(self, task: GoldTask, max_calls: int) -> None:
        self.locations = oracle_answer(task)
        self.max_calls = max_calls

    def __call__(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], tool_choice: ToolChoice
    ) -> AssistantTurn:
        if not any(m["role"] == "tool" for m in messages):
            calls = [
                ToolCall(
                    f"read-{i}",
                    "read",
                    json.dumps(
                        {"path": x.path, "start_line": x.start_line, "end_line": x.end_line}
                    ),
                )
                for i, x in enumerate(self.locations[: self.max_calls])
            ]
            return AssistantTurn(content=None, tool_calls=calls)
        answer = [
            {"path": x.path, "start_line": x.start_line, "end_line": x.end_line}
            for x in self.locations
        ]
        return AssistantTurn(
            content=None,
            tool_calls=[ToolCall("finish-0", "finish", json.dumps({"locations": answer}))],
        )
