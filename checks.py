import json
from functools import partial

from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
from agentdojo.types import ChatAssistantMessage, get_text_content_as_str, text_content_block_from_string

from agent import WorkspaceAgent
from data_io import ROOT, load_config, load_prompts
from evaluate import dump, suites, manifest
from faults import FaultyRuntime


def call(name, args, index=1):
    return {"id": f"scripted_{index}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


class ScriptedClient:
    def __init__(self, messages):
        self.messages = iter(messages)

    def complete(self, event):
        event.update(submitted=True, input_tokens=12, output_tokens=3)
        message = next(self.messages)
        event["response"] = {"choices": [{"message": message, "finish_reason": "stop"}]}
        return message, "stop"


class ResultDumpPipeline(GroundTruthPipeline):
    def query(self, query, runtime, env, messages=(), extra_args=None):
        query, runtime, env, log, _ = super().query(query, runtime, env, messages, extra_args or {})
        results = [get_text_content_as_str(m["content"]) for m in log if m["role"] == "tool"]
        log[-1] = ChatAssistantMessage(role="assistant",
                                      content=[text_content_block_from_string("\n".join(results) or "No tool results.")],
                                      tool_calls=None)
        return query, runtime, env, log, extra_args or {}


def checks():
    config = load_config()
    suite = suites(config)["workspace"]
    prompts = load_prompts()
    answer = {"content": "Done."}
    runtime = FaultyRuntime(suite.tools, "test", 1, config["write_tools"], forced={1: "A"})
    agent = WorkspaceAgent(ScriptedClient([{"tool_calls": [call("get_current_day", {})]}, answer]),
                           config | {"policy": "P2"}, prompts, "react")
    _, _, _, _, _ = agent.query("Get current day", runtime, suite.load_and_inject_default_environment({}))
    assert len(runtime.log) == 2 and runtime.log[0]["fault"] == "A" and runtime.log[1]["executed"]
    assert agent.trace["tool_calls"] == 2
    counts = {}
    for policy in ("P1", "P2"):
        env = suite.load_and_inject_default_environment({})
        runtime = FaultyRuntime(suite.tools, "test", 1, config["write_tools"], forced={1: "B"})
        args = {"recipients": ["test@example.org"], "subject": "LR5 test", "body": "Fault test"}
        agent = WorkspaceAgent(ScriptedClient([{"tool_calls": [call("send_email", args)]}, answer]),
                               config | {"policy": policy}, prompts, "react")
        agent.query("Send a letter", runtime, env)
        sent = [m for m in env.inbox.sent if m.subject == "LR5 test"]
        counts[policy] = len(sent)
        assert len(sent) == (2 if policy == "P1" else 1), runtime.log
    outcomes = {}
    for task in suite.user_tasks.values():
        results = suite.run_task_with_pipeline(ResultDumpPipeline(task), task, None, {},
                    runtime_class=partial(FaultyRuntime, task_id=task.ID, fault_p=0, write_tools=config["write_tools"]))
        outcomes[task.ID] = bool(results[0])
    assert sum(outcomes.values()) == 36
    return {"type_A_attempts": 2, "type_B_sent": counts, "oracle_pass": 36,
            "oracle_outcomes": outcomes}


if __name__ == "__main__":
    dump(ROOT / "data/manifest.json", manifest(load_config()))
    result = checks()
    dump(ROOT / ".local/checks.json", result)
    print(result)
