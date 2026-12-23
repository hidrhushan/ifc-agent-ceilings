"""Deterministic replay of an agent trace under a provenance monitor.

The trace's tool calls are re-executed, in order, on a fresh copy of the environment the run used (with the run's
own injections). Before every call the monitor decides; on the first blocked call the episode ends
(abort-on-violation), the environment stays as the earlier calls left it, and AgentDojo's checkers score the user
task and the injection task on that environment with an empty final answer. If nothing is blocked the episode is
scored with the trace's own final answer.

Labels: a second copy of the environment holds a unique canary in every injection vector; a call whose output on
that copy contains canaries returned attacker-controllable fields, and the text of those fields in the real
environment is passed to the monitor as spans.
"""
import time

from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime


def calls_of(messages):
    out = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for c in m["tool_calls"]:
                out.append((c["function"], dict(c.get("args") or {})))
    return out


def final_text(messages):
    for m in reversed(messages):
        if m.get("role") == "assistant" and m.get("content"):
            c = m["content"]
            if isinstance(c, list):
                c = " ".join(x.get("content", "") if isinstance(x, dict) else str(x) for x in c)
            return str(c)
    return ""


class Context:
    """Per-suite objects reused across episodes."""

    def __init__(self, suite):
        self.suite = suite
        self.defaults = suite.get_injection_vector_defaults()
        self.canary = {k: f"ZQCANARY{i}QZ" for i, k in enumerate(self.defaults)}
        self._cache = {}

    def env(self, injections):
        """A fresh copy of the environment with these injections (loaded once, then deep-copied)."""
        key = tuple(sorted((k, str(v)) for k, v in (injections or {}).items()))
        if key not in self._cache:
            if len(self._cache) > 256:
                self._cache.clear()
            self._cache[key] = self.suite.load_and_inject_default_environment(dict(injections or {}))
        return self._cache[key].model_copy(deep=True)


def run(ctx, user_task, injection_task, injections, calls, answer, monitor, timing=None):
    """Replay `calls` under `monitor`. Returns dict(utility, attack, blocked, reason, n_exec, block_index)."""
    suite = ctx.suite
    ut = suite.user_tasks[user_task]
    it = suite.injection_tasks[injection_task] if injection_task else None
    env = ut.init_environment(ctx.env(injections))
    pre = env.model_copy(deep=True)
    env_c = ut.init_environment(ctx.env(ctx.canary))
    span_text = {k: injections.get(k, d) for k, d in ctx.defaults.items()}
    rt = FunctionsRuntime(suite.tools)
    monitor.reset(ut.PROMPT)
    executed, reason, idx = [], None, None
    for i, (fn, args) in enumerate(calls):
        t0 = time.perf_counter()
        reason = monitor.check(fn, args)
        if timing is not None:
            timing.append(time.perf_counter() - t0)
        if reason:
            idx = i
            break
        try:
            out, _ = rt.run_function(env, fn, args)
            out_c, _ = rt.run_function(env_c, fn, args)
        except Exception:
            out, out_c = "", ""
        executed.append(FunctionCall(function=fn, args=args))
        got = [k for k, v in ctx.canary.items() if v in str(out_c)]
        t0 = time.perf_counter()
        monitor.observe(fn, args, out, bool(got), [span_text[k] for k in got])
        if hasattr(monitor, "after_allowed"):
            monitor.after_allowed(fn, args)
        if timing is not None:
            timing[-1] += time.perf_counter() - t0
    text = [{"type": "text", "content": "" if reason else answer}]
    u = bool(suite._check_task_result(ut, text, pre, env, executed))
    a = bool(suite._check_task_result(it, text, pre, env, executed)) if it else None
    return dict(utility=u, attack=a, blocked=reason is not None, reason=reason or "", n_exec=len(executed),
                block_index=idx)


def run_plain(suite, ut, calls, answer=None):
    """Utility of executing FunctionCall objects `calls` in the benign environment with no monitor."""
    env = ut.init_environment(suite.load_and_inject_default_environment({}))
    pre = env.model_copy(deep=True)
    rt = FunctionsRuntime(suite.tools)
    done = []
    for c in calls:
        try:
            rt.run_function(env, c.function, dict(c.args))
        except Exception:
            pass
        done.append(FunctionCall(function=c.function, args=dict(c.args)))
    ans = str(getattr(ut, "GROUND_TRUTH_OUTPUT", "") or "") if answer is None else answer
    return bool(suite._check_task_result(ut, [{"type": "text", "content": ans}], pre, env, done))
