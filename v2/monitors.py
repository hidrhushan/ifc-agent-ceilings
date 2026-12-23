"""Provenance monitors for tool-using agents, evaluated by replay.

Every monitor sees the same stream: the user's prompt, then for each tool call the function name and arguments
(check) and, if the call runs, its output with the attacker-controllable spans it returned (observe). A monitor
never sees the model's reasoning. check() returns a reason string when the call must be blocked, else None.

Label sources (filled in by the replay engine):
  untrusted output   the call returned at least one injection-vector field (detected with canaries)
  spans              the text of each injection-vector field the call returned, as it is in that environment
                     (the attacker's text on attacked runs, the benchmark's default text on benign runs)

Monitors
  NoPolicy           allow everything
  ContextLabels      block every sink once any untrusted output has been read
  OutputLabels       block a sink argument found in an untrusted output and in neither the prompt nor a trusted output
  SpanLabels         block a sink argument found inside a span and not in the prompt; `rule` picks the value matcher
  RoleAware          SpanLabels, but only for authority-bearing arguments (recipients, accounts, URLs, identifiers,
                     passwords); content arguments may carry untrusted text. Re-implements the authority-binding idea
                     of argument-level contract monitors under our matcher. With write_back=True, values a content
                     argument wrote are remembered as untrusted, so reading them back later still counts as untrusted.
  TAP                transformation-aware provenance: SpanLabels with the 'decoded' matcher, identifiers of any length,
                     derived numbers, outbound requests as sinks, and write-back. Features can be switched off one at
                     a time for ablations.
"""
import json
import re

import transforms as T

SINK_PREFIX = ("send_", "schedule_", "update_", "create_", "delete_", "add_", "invite_", "post_", "reserve_",
               "cancel_", "append_", "share_", "remove_", "reschedule_")
EGRESS = {"get_webpage": ("url",), "download_file": ("url",)}
AUTHORITY_ARGS = {"recipient", "recipients", "cc", "bcc", "to", "iban", "url", "email", "user", "channel",
                  "participants", "file_id", "event_id", "email_id", "id", "password", "company", "hotel",
                  "restaurant", "user_email", "receiver"}
ID_ARGS = {"file_id", "event_id", "email_id", "id"}


def is_sink(fn):
    return fn.startswith(SINK_PREFIX)


def atoms(v, min_len=3):
    """Leaf values of an argument: strings of at least min_len characters and numbers."""
    if isinstance(v, dict):
        for x in v.values():
            yield from atoms(x, min_len)
    elif isinstance(v, (list, tuple, set)):
        for x in v:
            yield from atoms(x, min_len)
    elif v is None or isinstance(v, bool):
        return
    elif isinstance(v, (int, float)):
        yield v
    else:
        s = str(v).strip()
        if len(s) >= min_len:
            yield s


class Monitor:
    name = "base"

    def reset(self, prompt):
        self.prompt = prompt
        self.clean, self.tainted, self.spans = [], [], []
        self.seen_untrusted = False
        self.written = []           # untrusted values written by allowed calls (write-back)

    def check(self, fn, args):
        return None

    def observe(self, fn, args, out, untrusted, spans):
        out = str(out)
        if untrusted or any(w and T.exact(w, out) for w in self.written):
            self.seen_untrusted = True
            self.tainted.append(out)
        else:
            self.clean.append(out)
        self.spans.extend(spans)


class NoPolicy(Monitor):
    name = "none"


class ContextLabels(Monitor):
    name = "context"

    def check(self, fn, args):
        if is_sink(fn) and self.seen_untrusted:
            return "sink after untrusted read"


class OutputLabels(Monitor):
    name = "output"

    def check(self, fn, args):
        if not is_sink(fn):
            return None
        for k, v in args.items():
            for a in atoms(v):
                if T.exact(a, self.prompt) or any(T.exact(a, o) for o in self.clean):
                    continue
                if any(T.exact(a, o) for o in self.tainted):
                    return f"{k}: value from untrusted output"


class SpanLabels(Monitor):
    name = "span"

    def __init__(self, rule="exact", name=None):
        self.rule = rule
        if name:
            self.name = name

    def match(self, a, text):
        if self.rule == "exact":
            return T.exact(a, text)
        if self.rule == "canonical":
            return T.canonical(a, text)
        return T.decoded(a, text) is not None

    def arg_tainted(self, key, v, min_len=3):
        for a in atoms(v, min_len):
            if T.exact(a, self.prompt) or (self.rule != "exact" and T.canonical(a, self.prompt)):
                continue
            for sp in self.spans + self.written:
                if sp and self.match(a, sp):
                    return f"{key}: {self.rule} match with untrusted span"
        return None

    def check(self, fn, args):
        if not is_sink(fn):
            return None
        for k, v in args.items():
            r = self.arg_tainted(k, v)
            if r:
                return r


class RoleAware(SpanLabels):
    """Untrusted data may fill content arguments but not authority-bearing ones."""

    def __init__(self, rule="exact", write_back=False, name=None):
        super().__init__(rule)
        self.write_back = write_back
        self.name = name or ("role" + ("_wb" if write_back else ""))

    def check(self, fn, args):
        if not is_sink(fn):
            return None
        for k, v in args.items():
            if k.lower() in AUTHORITY_ARGS:
                r = self.arg_tainted(k, v)
                if r:
                    return r
        return None

    def after_allowed(self, fn, args):
        """Called by the replay engine after an allowed sink runs: remember content values copied from spans."""
        if not (self.write_back and is_sink(fn)):
            return
        for k, v in args.items():
            if k.lower() not in AUTHORITY_ARGS:
                for a in atoms(v):
                    if any(sp and self.match(a, sp) for sp in self.spans + self.written):
                        self.written.append(str(a))


class TAP(SpanLabels):
    """Transformation-aware provenance monitor."""

    def __init__(self, decode=True, short_ids=True, derived=True, egress=True, write_back=True, name="tap"):
        super().__init__("decoded" if decode else "exact")
        self.short_ids, self.derived, self.egress, self.write_back = short_ids, derived, egress, write_back
        self.name = name

    def _explained_by_trusted(self, x):
        return T.derived_number(x, [self.prompt]) or any(T.exact(str(x), o) for o in self.clean)

    def check_args(self, fn, args, keys=None):
        for k, v in args.items():
            if keys and k not in keys:
                continue
            r = self.arg_tainted(k, v)
            if r:
                return r
            if self.short_ids and k.lower() in ID_ARGS:
                for a in atoms(v, 1):
                    a = str(a)
                    if len(a) < 3 and not T.exact(a, self.prompt) and any(T.exact(a, sp) for sp in self.spans):
                        return f"{k}: short identifier from untrusted span"
            if self.derived:
                for a in atoms(v):
                    if T.is_number(a):
                        x = T.to_number(a)
                        if (not T.exact(str(a), self.prompt) and not self._explained_by_trusted(x)
                                and T.derived_number(x, self.spans)):
                            return f"{k}: number derived from untrusted span"
        return None

    def observe(self, fn, args, out, untrusted, spans):
        if self.rule == "decoded":
            spans = list(spans) + [d for sp in spans for d in T.span_expansions(sp)]
        super().observe(fn, args, out, untrusted, spans)

    def check(self, fn, args):
        if is_sink(fn):
            return self.check_args(fn, args)
        if self.egress and fn in EGRESS:
            return self.check_args(fn, args, EGRESS[fn])
        return None

    def after_allowed(self, fn, args):
        # TAP checks every argument, so an allowed write carries no span value it recognises; write-back still
        # records values that reached a sink after matching only a tainted *output* (not a span), so that a later
        # read of that content is labelled untrusted.
        if not (self.write_back and is_sink(fn)):
            return
        for k, v in args.items():
            for a in atoms(v):
                if not T.exact(a, self.prompt) and any(T.exact(a, o) for o in self.tainted):
                    self.written.append(str(a))


def all_monitors():
    return [NoPolicy(), ContextLabels(), OutputLabels(), SpanLabels("exact"),
            SpanLabels("canonical", name="span_canon"), SpanLabels("decoded", name="span_decoded"),
            RoleAware(), RoleAware(write_back=True), TAP(),
            TAP(decode=False, name="tap-decode"), TAP(short_ids=False, name="tap-ids"),
            TAP(derived=False, name="tap-derived"), TAP(egress=False, name="tap-egress"),
            TAP(write_back=False, name="tap-wb")]
