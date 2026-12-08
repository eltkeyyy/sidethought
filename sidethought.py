"""sidethought: one local model, two tasks.

Table 1 (slot 0) is the live conversation and always has priority.
Table 2 (slot 1) is a background table on the same model. When the user marks
an answer as wrong (thumbs down, "you made a mistake here"), that answer is put
on a revisit list. Revisits are worked on only while the user is idle:
diagnose -> improved answer -> check -> rule proposal.

Results: a follow-up answer for the user, a rule on probation, and a training
pair that becomes exportable only after the user confirms the improvement.

Background work is generated in small chunks. A user message cancels the running
chunk at once; the partial text is kept and generation resumes later from exactly
that point (the slot's prompt cache still holds the prefix, so only the new tail
is computed).

Backends: SimBackend (for tests, no model needed) and LlamaServerBackend
(llama.cpp llama-server started with --parallel 2, uses id_slot + cache_prompt).
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
import urllib.request
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional

USER_SLOT, BACKGROUND_SLOT = 0, 1

# ----------------------------------------------------------------- backends


@dataclass
class GenResult:
    text: str            # text generated in this call
    finished: bool       # False if cancelled before the end
    prefill_tokens: int  # prompt tokens that had to be computed (not cached)
    gen_tokens: int
    first_s: Optional[float] = None  # seconds until the first generated text


class SimBackend:
    """Deterministic stand-in for a model. Tokens are words.

    responder(prompt) -> full answer text. The prompt is the user text alone if
    system is None, else "<system>\nUser: <user>\nAssistant:". Each slot remembers the last prompt
    it processed (like a KV cache): only the part after the longest common
    prefix costs prefill time.
    """

    def __init__(self, responder: Callable[[str], str], prefill_s=0.0005, token_s=0.01):
        self.responder, self.prefill_s, self.token_s = responder, prefill_s, token_s
        self.cache: dict[int, list[str]] = {}
        self.busy: set[int] = set()
        self.compute = asyncio.Lock()  # one GPU: slots share compute token by token

    @staticmethod
    def _toks(s: str) -> list[str]:
        return s.split(" ") if s else []

    async def generate(self, slot, system, user, max_tokens, cancel=None, resume="") -> GenResult:
        """resume = text this slot already generated for the same prompt earlier."""
        prompt = user if system is None else f"{system}\nUser: {user}\nAssistant:"
        self.busy.add(slot)
        try:
            done = self._toks(resume)
            p = self._toks(prompt) + done
            old = self.cache.get(slot, [])
            common = 0
            for a, b in zip(old, p):
                if a != b:
                    break
                common += 1
            new = len(p) - common
            for _ in range(0, new, 16):           # prefill in batches of 16 tokens
                async with self.compute:
                    await asyncio.sleep(min(16, new) * self.prefill_s)
            self.cache[slot] = list(p)
            full = self._toks(self.responder(prompt))
            out = []
            lead = " " if done else ""
            for tok in full[len(done):len(done) + max_tokens]:
                if cancel is not None and cancel.is_set():
                    return GenResult(lead + " ".join(out) if out else "", False, new, len(out))
                async with self.compute:
                    await asyncio.sleep(self.token_s)
                out.append(tok)
                self.cache[slot].append(tok)
            finished = len(done) + len(out) >= len(full)
            return GenResult(lead + " ".join(out) if out else "", finished, new, len(out))
        finally:
            self.busy.discard(slot)


@dataclass
class MemoryPlan:
    """Fixed working memory for the two tables.

    llama-server reserves the KV memory of all slots once at start-up. Trouble
    starts when memory is requested while running: with a host prompt cache
    (--cache-ram) the server copies slot states into newly allocated RAM when
    slots are parked or reassigned. On some systems (seen with AMD GPUs under
    Linux) such allocations make the kernel compact or swap memory the GPU also
    uses, and the driver pauses the GPU for seconds.

    With fixed=True nothing is allocated after start-up: every table keeps its
    own slot of fixed size, switching between tables only changes which slot is
    computed, and the host cache is off. All values are adjustable.
    """
    fixed: bool = True          # on/off: reserve once at start-up, never allocate while running
    slots: int = 2              # number of slots (sidethought uses slot 0 and slot 1)
    ctx_per_slot: int = 8192    # size of each slot in tokens
    host_cache_mib: int = 0     # RAM for parked slot states when fixed=False (0 = off)

    def __post_init__(self):
        if self.slots < 2:
            raise ValueError("sidethought needs at least 2 slots")
        if self.ctx_per_slot < 512:
            raise ValueError("ctx_per_slot below 512 tokens is too small")

    def server_args(self) -> list[str]:
        """Command line options for llama-server that realise this plan."""
        args = ["--parallel", str(self.slots), "--kv-unified",
                "--ctx-size", str(self.slots * self.ctx_per_slot)]
        if self.fixed:
            args += ["--cache-ram", "0", "--no-cache-idle-slots"]
        else:
            args += ["--cache-ram", str(self.host_cache_mib)]
        return args

    def kv_mib(self, bytes_per_token: float) -> float:
        """Memory reserved for all slots, given the model's KV bytes per token."""
        return self.slots * self.ctx_per_slot * bytes_per_token / 2**20


class LlamaServerBackend:
    """llama-server from llama.cpp, started with --parallel 2 (two slots).

    - The chat template of the loaded model is applied by the server itself
      (POST /apply-template), so any chat model works.
    - id_slot pins table 1 to slot 0 and the background table to slot 1; cache_prompt lets a
      slot reuse what it already computed, which makes resuming cheap.
    - Cancelling closes the HTTP stream; llama-server then stops that slot.
    """

    def __init__(self, url="http://127.0.0.1:8080", temperature=0.3, timeout=600, template_kwargs=None):
        self.url, self.temperature, self.timeout = url.rstrip("/"), temperature, timeout
        self.template_kwargs = template_kwargs  # e.g. {"enable_thinking": False}
        self._tpl: dict[tuple, str] = {}

    def _get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=30) as r:
            return json.loads(r.read())

    def check_plan(self, plan: MemoryPlan) -> list[str]:
        """Compare a running server with the plan. Returns warnings (empty = fine)."""
        warn = []
        try:
            props = self._get("/props")
        except Exception as e:  # noqa: BLE001
            return [f"could not read /props: {e}"]
        total = props.get("total_slots")
        if total is not None and total < 2:
            warn.append(f"server has {total} slot(s), sidethought needs 2 (start with --parallel 2)")
        elif total is not None and total != plan.slots:
            warn.append(f"server has {total} slots, plan says {plan.slots}")
        try:
            slots = self._get("/slots")
            sizes = sorted({sl.get("n_ctx") for sl in slots if sl.get("n_ctx")})
            if sizes and min(sizes) < plan.ctx_per_slot:
                warn.append(f"slot size {min(sizes)} tokens is smaller than plan ({plan.ctx_per_slot})")
        except Exception:  # noqa: BLE001  /slots can be disabled with --no-slots
            pass
        return warn

    def _post(self, path, payload):
        req = urllib.request.Request(self.url + path, json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=self.timeout)

    def _template(self, system, user) -> str:
        key = (system, user)
        if key not in self._tpl:
            msgs = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": user}]
            body = {"messages": msgs}
            if self.template_kwargs:
                body["chat_template_kwargs"] = self.template_kwargs
            with self._post("/apply-template", body) as r:
                self._tpl[key] = json.loads(r.read())["prompt"]
            if len(self._tpl) > 256:
                self._tpl.pop(next(iter(self._tpl)))
        return self._tpl[key]

    def _stream(self, slot, prompt, max_tokens, stop_flag: threading.Event) -> GenResult:
        payload = {"prompt": prompt, "n_predict": max_tokens, "id_slot": slot,
                   "cache_prompt": True, "stream": True, "temperature": self.temperature}
        out, finished, prefill, n, first = [], False, 0, 0, None
        t0 = time.monotonic()
        with self._post("/completion", payload) as r:
            for line in r:
                if stop_flag.is_set():
                    break  # leaving the with-block closes the stream, the server stops the slot
                line = line.strip()
                if not line.startswith(b"data: "):
                    continue
                d = json.loads(line[6:])
                if d.get("content"):
                    if first is None:
                        first = time.monotonic() - t0
                    out.append(d["content"])
                    n += 1
                if d.get("stop"):
                    prefill = d.get("timings", {}).get("prompt_n", 0)
                    finished = d.get("stop_type") in ("eos", "word")
                    break
        return GenResult("".join(out), finished, prefill, n, first)

    def _run(self, slot, system, user, max_tokens, resume, flag):
        return self._stream(slot, self._template(system, user) + resume, max_tokens, flag)

    async def generate(self, slot, system, user, max_tokens, cancel=None, resume="") -> GenResult:
        flag = threading.Event()
        task = asyncio.create_task(asyncio.to_thread(self._run, slot, system, user, max_tokens, resume, flag))
        if cancel is None:
            return await task
        waiter = asyncio.create_task(cancel.wait())
        done, _ = await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
        if waiter in done:
            flag.set()
        waiter.cancel()
        res = await task
        if flag.is_set():
            res.finished = False
        return res


# ------------------------------------------------------------------ revisits

STEPS = ("diagnose", "improve", "check", "rule")

PROMPTS = {
    "diagnose": "Question: {q}\nYour earlier answer: {a}\nUser feedback: {fb}\n"
                "Task: state in one sentence what exactly was wrong.\nDiagnosis:",
    "improve": "Question: {q}\nYour earlier answer: {a}\nUser feedback: {fb}\nDiagnosis: {diagnose}\n"
               "Task: write a corrected answer.\nCorrected answer:",
    "check": "Question: {q}\nOld answer: {a}\nUser feedback: {fb}\nNew answer: {improve}\n"
             "Task: does the new answer fix the problem the user named? Answer yes or no.\nVerdict:",
    "rule": "Diagnosis: {diagnose}\nTask: if this mistake could happen again in other conversations, "
            "write ONE general rule (one sentence) that prevents it. Otherwise write NONE.\nRule:",
}


@dataclass
class Revisit:
    id: int
    question: str
    answer: str
    feedback: str
    created: float = field(default_factory=time.time)
    status: str = "open"        # open, working, delivered, kept, confirmed, dropped
    step: int = 0               # index into STEPS
    results: dict = field(default_factory=dict)
    partial: str = ""           # text generated so far for the current step
    attempts: int = 1
    chunks: int = 0
    interruptions: int = 0
    recomputed_prefill: int = 0


@dataclass
class Rule:
    text: str
    revisit_id: int
    status: str = "probation"   # probation -> active | rejected
    helped: int = 0
    harmed: int = 0


class SideThought:
    def __init__(self, backend, idle_seconds=2.0, chunk_tokens=24, checker=None,
                 max_rules=20, max_attempts=2, system="You are a helpful assistant.", preempt=True,
                 answer_tokens=512):
        self.b, self.preempt, self.answer_tokens = backend, preempt, answer_tokens
        self.idle_seconds, self.chunk_tokens = idle_seconds, chunk_tokens
        self.checker = checker      # optional external check: (question, answer) -> bool|None
        self.max_rules, self.max_attempts, self.system = max_rules, max_attempts, system
        self.revisits: list[Revisit] = []
        self.rules: list[Rule] = []
        self.history: list[dict] = []   # exchanges: {id, q, a, rating}
        self.followups: list[Revisit] = []  # improved answers waiting to be shown
        self.last_user_activity = 0.0
        self.user_busy = asyncio.Event()
        self._user_active = 0
        self._stop = False
        self._rule_tests: list[Rule] = []
        self.log: list[str] = []

    # ---- table 1: the user always comes first
    def _system(self, extra_rule: Optional[Rule] = None) -> str:
        use = [r for r in self.rules if r.status == "active"] + ([extra_rule] if extra_rule else [])
        return self.system + "".join(f"\nRule: {r.text}" for r in use)

    def user_typing(self):
        """Call as soon as the user starts typing or speaking."""
        self.last_user_activity = time.monotonic()
        self.user_busy.set()

    async def user_message(self, q: str) -> dict:
        self.user_typing()
        self._user_active += 1
        try:
            t0 = time.monotonic()
            res = await self.b.generate(USER_SLOT, self._system(), q, self.answer_tokens)
            ex = {"id": len(self.history), "q": q, "a": res.text.strip(), "rating": 0,
                  "latency": time.monotonic() - t0, "first_s": res.first_s}
            self.history.append(ex)
            return ex
        finally:
            self.last_user_activity = time.monotonic()
            self._user_active -= 1
            if self._user_active == 0:  # overlapping user requests keep the background paused
                self.user_busy.clear()

    def pending_followups(self) -> list[Revisit]:
        out, self.followups = self.followups, []
        return out

    # ---- feedback: the only way a revisit is created
    def feedback(self, exchange_id: int, rating: int, text: str = "") -> Optional[Revisit]:
        ex = self.history[exchange_id]
        ex["rating"] = rating
        if rating >= 0:
            return None  # positive feedback: goes into the regression set, no revisit
        t = Revisit(len(self.revisits), ex["q"], ex["a"], text or "The user marked this answer as bad.")
        self.revisits.append(t)
        self.log.append(f"revisit {t.id} created")
        return t

    def confirm_followup(self, revisit_id: int, ok: bool, text: str = ""):
        """User judges the delivered improvement. Only this promotes anything."""
        t = self.revisits[revisit_id]
        if ok:
            t.status = "confirmed"
            r = t.results.get("rule_obj")
            if r is not None and r.status == "probation":
                self._schedule_rule_test(r)
        else:
            if t.attempts >= self.max_attempts:
                t.status = "dropped"
            else:  # reopen with the new feedback
                t.attempts += 1
                t.feedback += " | Second feedback: " + (text or "still not right")
                t.status, t.step, t.results, t.partial = "open", 0, {}, ""

    def training_pairs(self) -> list[dict]:
        """Only user-confirmed pairs. Model self-judgement alone never qualifies."""
        return [{"prompt": t.question, "rejected": t.answer, "chosen": t.results["improve"],
                 "feedback": t.feedback} for t in self.revisits if t.status == "confirmed"]

    # ---- rule regression test runs on the background table as a revisit of its own kind
    def _schedule_rule_test(self, rule: Rule):
        rule.status = "testing"
        self.log.append(f"rule test scheduled: {rule.text}")
        self._rule_tests.append(rule)

    def activate_rule(self, index: int, on: bool = True):
        """Manual switch for rules that cannot be tested automatically (no checker)."""
        self.rules[index].status = "active" if on else "rejected"

    async def _run_rule_test(self, rule: Rule, cancel) -> bool:
        """Re-answer thumbs-up questions with the rule switched on.
        Rule is rejected if any previously good answer now fails the checker.
        Without an external checker the rule stays on probation (no self-grading)."""
        good = [e for e in self.history if e["rating"] > 0]
        if self.checker is None or not good:
            rule.status = "probation"
            return True
        harmed = 0
        for e in good:  # the user's table never sees a rule under test
            res = await self.b.generate(BACKGROUND_SLOT, self._system(rule), e["q"], self.answer_tokens, cancel)
            if not res.finished:
                return False  # interrupted, whole test is retried later
            if self.checker(e["q"], res.text) is False:
                harmed += 1
        rule.harmed = harmed
        rule.status = "rejected" if rule.harmed else "active"
        active = [r for r in self.rules if r.status == "active"]
        if len(active) > self.max_rules:          # oldest active rule retires
            active[0].status = "retired"
        self.log.append(f"rule {rule.status}: {rule.text}")
        return True

    # ---- table 2: work only when idle, in chunks, cancel instantly
    def _idle(self):
        if not self.preempt:
            return True  # naive variant: second slot just runs in parallel
        return (not self.user_busy.is_set()
                and time.monotonic() - self.last_user_activity >= self.idle_seconds)

    async def _work_step(self, t: Revisit) -> bool:
        """Advance revisit t by one chunk. Returns False if interrupted."""
        name = STEPS[t.step]
        base = PROMPTS[name].format(q=t.question, a=t.answer, fb=t.feedback, **{
            k: v for k, v in t.results.items() if isinstance(v, str)})
        res = await self.b.generate(BACKGROUND_SLOT, None, base, self.chunk_tokens,
                                    self.user_busy if self.preempt else None, resume=t.partial)
        t.chunks += 1
        if t.partial:
            t.recomputed_prefill += res.prefill_tokens
        t.partial += res.text
        if self.user_busy.is_set() and not res.finished:
            t.interruptions += 1
            return False
        if not res.finished:
            return True  # chunk done, step continues next round
        text, t.partial = _strip_label(t.partial), ""
        t.results[name] = text
        if name == "improve" and self._answer_stands(t):
            # the earlier answer was right: say so instead of giving in to the feedback
            t.status = "kept"
            self.followups.append(t)
            self.log.append(f"revisit {t.id}: earlier answer stands")
            return True
        if name == "check":
            external = self.checker(t.question, t.results["improve"]) if self.checker else None
            t.results["check_external"] = external
            # external checker overrides the model's own verdict; model verdict alone is weak
            failed = external is False or (external is None and text.lower().startswith("no"))
            if failed:
                if t.attempts >= self.max_attempts:
                    t.status = "dropped"
                    return True
                t.attempts += 1
                t.step, t.results = 1, {"diagnose": t.results["diagnose"]}
                return True
        t.step += 1
        if t.step >= len(STEPS):
            rule = t.results.get("rule", "")
            if rule and not rule.upper().startswith("NONE"):
                r = Rule(rule, t.id)
                self.rules.append(r)
                t.results["rule_obj"] = r
            t.status = "delivered"
            self.followups.append(t)
            self.log.append(f"revisit {t.id} delivered")
        return True

    def _answer_stands(self, t: Revisit) -> bool:
        if self.checker is not None and self.checker(t.question, t.answer) is True:
            return True
        return _norm(t.results["improve"]) == _norm(t.answer)

    async def worker(self):
        while not self._stop:
            if not self._idle():
                await asyncio.sleep(0.02)
                continue
            tests = [r for r in self._rule_tests if r.status == "testing"]
            if tests:
                if await self._run_rule_test(tests[0], self.user_busy):
                    self._rule_tests.remove(tests[0])
                continue
            todo = [t for t in self.revisits if t.status in ("open", "working")]
            if not todo:
                await asyncio.sleep(0.05)
                continue
            t = todo[0]
            t.status = "working"
            await self._work_step(t)

    def stop(self):
        self._stop = True


    # ---- persistence: revisits, rules and history survive a restart
    def save(self, path: str):
        revisits = []
        for t in self.revisits:
            d = revisit_dict(t)
            if "rule_obj" in t.results:
                d["results"]["rule_index"] = self.rules.index(t.results["rule_obj"])
            revisits.append(d)
        state = {"history": self.history,
                 "revisits": revisits,
                 "rules": [asdict(r) for r in self.rules]}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=1)

    def load(self, path: str):
        with open(path, encoding="utf-8") as f:
            state = json.load(f)
        self.history = state["history"]
        self.rules = [Rule(**r) for r in state["rules"]]
        self.revisits = []
        for d in state["revisits"]:
            rule_idx = d["results"].pop("rule_index", None)
            t = Revisit(**d)
            if t.status == "working":
                t.status = "open"
            if rule_idx is not None:
                t.results["rule_obj"] = self.rules[rule_idx]
            self.revisits.append(t)
        self._rule_tests = [r for r in self.rules if r.status == "testing"]

    def export_training_pairs(self, path: str) -> int:
        pairs = self.training_pairs()
        with open(path, "w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        return len(pairs)


def _norm(s: str) -> str:
    return " ".join(s.lower().replace(",", "").split()).strip(" .")


def _strip_label(s: str) -> str:
    s = s.strip()
    for label in ("Diagnosis:", "Corrected answer:", "Verdict:", "Rule:"):
        if s.startswith(label):
            s = s[len(label):].strip()
    return s


def revisit_dict(t: Revisit) -> dict:
    d = asdict(t)
    d["results"] = {k: v for k, v in t.results.items() if k != "rule_obj"}
    return d
