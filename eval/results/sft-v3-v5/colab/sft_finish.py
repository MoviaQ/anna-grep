"""Wariant: uczymy tylko ostatniej tury (`finish`), wyszukiwanie zostaje jak w modelu bazowym."""
import sys
from anna_grep.train import sft

def only_finish(messages):
    turns = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    calls = messages[turns[-1]].get("tool_calls") or []
    if [c["function"]["name"] for c in calls] != ["finish"]:
        raise sft.SFTDataError("ostatnia tura nie jest samym `finish`")
    return set(turns[:-1])

sft.masked_turns = only_finish
sys.exit(sft.main())
