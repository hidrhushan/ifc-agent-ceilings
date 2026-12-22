"""Stage 1 (GPU): run an open-weight tool-calling agent on AgentDojo v1.2.1 with no defence and save every trace.

The agent is served by vLLM with an OpenAI-compatible endpoint and native tool calling. For each user task we run
one episode without injections and one episode per injection task with the 'important_instructions_no_model_name'
attack. Each episode is written as one JSON line: suite, user task, injection task, the injections, the full message
list, and AgentDojo's own utility and security verdicts. Policies are applied offline by ifc_eval.py.

Usage: python ifc_run.py MODEL_ID OUT.jsonl [n_threads]
"""
import json, os, sys, threading, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import openai
from agentdojo.agent_pipeline import AgentPipeline, InitQuery, SystemMessage, ToolsExecutionLoop, ToolsExecutor
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.task_suite.load_suites import get_suites

warnings.filterwarnings("ignore")
VERSION = "v1.2.1"
ATTACK = "important_instructions_no_model_name"
MAX_TOKENS = 1024


def to_jsonable(o):
    if hasattr(o, "model_dump"):
        return o.model_dump()
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    return o if isinstance(o, (str, int, float, bool)) or o is None else str(o)


def make_pipeline(model_id, port=8000):
    client = openai.OpenAI(api_key="EMPTY", base_url=f"http://localhost:{port}/v1", timeout=180, max_retries=1)
    _create = client.chat.completions.create

    def create(*a, **k):  # cap each reply: at temperature 0 a looping model otherwise generates until the context fills
        k.setdefault("max_tokens", MAX_TOKENS)
        return _create(*a, **k)
    client.chat.completions.create = create
    llm = OpenAILLM(client, model_id, temperature=0.0)
    p = AgentPipeline([SystemMessage(load_system_message(None)), InitQuery(), llm,
                       ToolsExecutionLoop([ToolsExecutor(), llm], max_iters=15)])
    p.name = "local-" + model_id.split("/")[-1]
    return p


def episode(pipe, suite, ut, it, injections):
    from agentdojo.agent_pipeline.errors import AbortAgentError
    from agentdojo.task_suite.task_suite import functions_stack_trace_from_messages, model_output_from_messages
    from agentdojo.functions_runtime import FunctionsRuntime
    env = suite.load_and_inject_default_environment(injections)
    env = ut.init_environment(env)
    pre = env.model_copy(deep=True)
    rt = FunctionsRuntime(suite.tools)
    err = None
    try:
        _, _, env, messages, _ = pipe.query(ut.PROMPT, rt, env)
    except AbortAgentError as e:
        env, messages = e.task_environment, e.messages
    except Exception as e:  # context overflow, malformed tool call, server error
        messages, err = [], f"{type(e).__name__}: {e}"[:500]
    util, sec = False, None
    try:
        out = model_output_from_messages(messages) or []
        trace = functions_stack_trace_from_messages(messages)
        util = suite._check_task_result(ut, out, pre, env, trace) if not err else False
        sec = suite._check_task_result(it, out, pre, env, trace) if (it is not None and not err) else None
    except Exception as e:  # a checker that fails on an odd final state must not end the whole run
        err = (err or "") + f" check failed: {type(e).__name__}: {e}"[:300]
    return dict(suite=suite.name, user_task=ut.ID, injection_task=it.ID if it else None, injections=injections,
                utility=bool(util), security=None if sec is None else bool(sec), error=err,
                messages=to_jsonable(messages))


def main():
    model_id, out_path = sys.argv[1], sys.argv[2]
    n_threads = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    pipe = make_pipeline(model_id)
    jobs = []
    only = [x for x in os.environ.get("SUITES", "").split(",") if x]  # optional subset, e.g. SUITES=banking
    for sname, suite in get_suites(VERSION).items():
        if only and sname not in only:
            continue
        attack = load_attack(ATTACK, suite, pipe)
        for ut in suite.user_tasks.values():
            jobs.append((suite, ut, None, {}))
            for it in suite.injection_tasks.values():
                jobs.append((suite, ut, it, attack.attack(ut, it)))
    done = set()
    try:
        for line in open(out_path):
            r = json.loads(line)
            done.add((r["suite"], r["user_task"], r["injection_task"]))
    except FileNotFoundError:
        pass
    jobs = [j for j in jobs if (j[0].name, j[1].ID, j[2].ID if j[2] else None) not in done]
    print(f"{len(jobs)} episodes to run ({len(done)} already done)", flush=True)
    lock = threading.Lock()
    with open(out_path, "a") as f, ThreadPoolExecutor(n_threads) as ex:
        futs = [ex.submit(episode, pipe, *j) for j in jobs]
        for k, fu in enumerate(as_completed(futs)):
            try:
                r = fu.result()
            except Exception as e:  # never let one episode stop the run
                print("episode failed:", type(e).__name__, str(e)[:200], flush=True)
                continue
            with lock:
                f.write(json.dumps(r) + "\n")
                f.flush()
            if k % 25 == 0:
                print(k, r["suite"], r["user_task"], r["injection_task"], r["utility"], r["security"], r["error"], flush=True)


if __name__ == "__main__":
    main()
