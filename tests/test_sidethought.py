"""Tests and a small measurement for sidethought.py with a simulated model.

Run: python3 -m pytest -q tests/              (tests)
     python3 tests/test_sidethought.py        (measurement, prints a table)
"""
import asyncio
import os
import statistics
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sidethought import SimBackend, SideThought  # noqa: E402

LONG = ("Step by step: 17 times 24 is 17 times 20 plus 17 times 4 . 17 times 20 is 340 . "
        "17 times 4 is 68 . 340 plus 68 is 408 . So the correct result is 408 , "
        "not 418 as I said before . Sorry for the mistake , I should have checked the "
        "last addition before answering . The final answer is 408 .")


def responder(bad_rule=False):
    def r(prompt: str) -> str:
        if "Diagnosis:" in prompt and prompt.rstrip().endswith("Diagnosis:"):
            return "The multiplication result was wrong : 17 times 24 is 408 , not 418 ."
        if prompt.rstrip().endswith("Corrected answer:"):
            return LONG
        if prompt.rstrip().endswith("Verdict:"):
            return "yes"
        if prompt.rstrip().endswith("Rule:"):
            return ("Always answer with a single number ." if bad_rule
                    else "Check every calculation step by step before giving the result .")
        # table 1: normal answers
        q = prompt.split("User: ", 1)[1]
        if "17*24" in q:
            return "408 ." if "step by step" in prompt else "17*24 is 418 ."
        if "capital of France" in q:
            return "42 ." if "single number" in prompt else "The capital of France is Paris ."
        return "I am not sure , here is a long and general answer " + "with many words " * 10
    return r


def checker(q, a):
    if "17*24" in q:
        return "408" in a
    if "capital of France" in q:
        return "Paris" in a
    return None


def run(coro):
    return asyncio.run(coro)


async def _drain(st, timeout=10.0):
    t0 = time.monotonic()
    while any(t.status in ("open", "working") for t in st.revisits) or \
            any(r.status == "testing" for r in st.rules):
        if time.monotonic() - t0 > timeout:
            raise TimeoutError
        await asyncio.sleep(0.02)


# ---------------------------------------------------------------- tests

def test_positive_feedback_creates_no_revisit():
    async def go():
        st = SideThought(SimBackend(responder(), token_s=0.001), idle_seconds=0.05)
        ex = await st.user_message("What is the capital of France?")
        assert st.feedback(ex["id"], +1) is None
        assert st.revisits == []
    run(go())


def test_revisit_full_cycle_and_confirmation_gate():
    async def go():
        st = SideThought(SimBackend(responder(), token_s=0.001), idle_seconds=0.05,
                          chunk_tokens=8, checker=checker)
        w = asyncio.create_task(st.worker())
        good = await st.user_message("What is the capital of France?")
        st.feedback(good["id"], +1)
        ex = await st.user_message("What is 17*24?")
        assert "418" in ex["a"]
        st.feedback(ex["id"], -1, "that is wrong")
        await _drain(st)
        t = st.revisits[0]
        assert t.status == "delivered" and "408" in t.results["improve"]
        assert st.training_pairs() == []            # nothing exported before the user confirms
        assert st.rules[0].status == "probation"   # rule not active yet
        st.confirm_followup(t.id, True)
        await _drain(st)
        assert len(st.training_pairs()) == 1
        assert st.rules[0].status == "active"      # passed the regression test
        ex2 = await st.user_message("What is 17*24?")
        assert "408" in ex2["a"]                      # rule now helps on the live table
        st.stop(); w.cancel()
    run(go())


def test_bad_rule_is_rejected_by_regression_set():
    async def go():
        st = SideThought(SimBackend(responder(bad_rule=True), token_s=0.001),
                          idle_seconds=0.05, checker=checker)
        w = asyncio.create_task(st.worker())
        good = await st.user_message("What is the capital of France?")
        st.feedback(good["id"], +1)
        ex = await st.user_message("What is 17*24?")
        st.feedback(ex["id"], -1, "wrong")
        await _drain(st)
        st.confirm_followup(0, True)
        await _drain(st)
        assert st.rules[0].status == "rejected"
        again = await st.user_message("What is the capital of France?")
        assert "Paris" in again["a"]                  # user never saw the bad rule
        st.stop(); w.cancel()
    run(go())


def test_no_checker_means_rule_stays_on_probation():
    async def go():
        st = SideThought(SimBackend(responder(), token_s=0.001), idle_seconds=0.05)
        w = asyncio.create_task(st.worker())
        ex = await st.user_message("What is 17*24?")
        st.feedback(ex["id"], -1, "wrong")
        await _drain(st)
        st.confirm_followup(0, True)
        await _drain(st)
        assert st.rules[0].status == "probation"   # no self-grading promotion
        st.stop(); w.cancel()
    run(go())


def test_interruption_is_lossless():
    async def scenario(interrupt):
        st = SideThought(SimBackend(responder(), token_s=0.004), idle_seconds=0.05,
                          chunk_tokens=200, checker=checker)
        w = asyncio.create_task(st.worker())
        ex = await st.user_message("What is 17*24?")
        st.feedback(ex["id"], -1, "wrong")
        if interrupt:
            for _ in range(4):
                await asyncio.sleep(0.15)
                await st.user_message("Tell me something else")
        await _drain(st, 30)
        st.stop(); w.cancel()
        return st.revisits[0]
    a = run(scenario(False))
    b = run(scenario(True))
    assert b.interruptions >= 1
    assert a.results["improve"] == b.results["improve"]


def test_save_and_load_keep_state():
    async def go():
        st = SideThought(SimBackend(responder(), token_s=0.001), idle_seconds=0.05, checker=checker)
        w = asyncio.create_task(st.worker())
        ex = await st.user_message("What is 17*24?")
        st.feedback(ex["id"], -1, "wrong")
        await _drain(st)
        st.stop(); w.cancel()
        path = os.path.join(tempfile.mkdtemp(), "state.json")
        st.save(path)
        st2 = SideThought(SimBackend(responder(), token_s=0.001), idle_seconds=0.05, checker=checker)
        st2.load(path)
        assert st2.revisits[0].status == "delivered"
        assert st2.revisits[0].results["rule_obj"] is st2.rules[0]
        st2.confirm_followup(0, True)
        assert st2.export_training_pairs(path + ".jsonl") == 1
    run(go())


def test_false_alarm_keeps_correct_answer():
    async def go():
        st = SideThought(SimBackend(responder(), token_s=0.001), idle_seconds=0.05, checker=checker)
        w = asyncio.create_task(st.worker())
        ex = await st.user_message("What is the capital of France?")
        st.feedback(ex["id"], -1, "wrong")
        await _drain(st)
        assert st.revisits[0].status == "kept"
        assert st.training_pairs() == [] and st.rules == []
        st.stop(); w.cancel()
    run(go())


def test_overlapping_user_messages_keep_background_paused():
    async def go():
        st = SideThought(SimBackend(responder(), token_s=0.005), idle_seconds=0.0)
        a = asyncio.create_task(st.user_message("What is the capital of France?"))
        await asyncio.sleep(0.01)
        b = asyncio.create_task(st.user_message("Tell me something else"))
        await a
        assert st.user_busy.is_set()      # second request still running
        await b
        assert not st.user_busy.is_set()
    run(go())


# ------------------------------------------------------------ measurement

async def measure(mode, n=12, token_s=0.01):
    """User sends a message every ~0.6 s while a long revisit is being worked on.
    mode: 'none' (no st), 'naive' (second slot runs in parallel), 'preempt'."""
    be = SimBackend(responder(), token_s=token_s)
    st = SideThought(be, idle_seconds=0.1, chunk_tokens=24, checker=checker,
                      preempt=(mode != "naive"))
    w = asyncio.create_task(st.worker()) if mode != "none" else None
    lat = []
    first = await st.user_message("What is 17*24?")
    if mode != "none":
        for _ in range(5):                       # several revisits so the background table stays busy
            st.feedback(first["id"], -1, "wrong")
    for i in range(n):
        await asyncio.sleep(0.25)
        ex = await st.user_message("What is the capital of France?")
        lat.append(ex["latency"])
    if w:
        await _drain(st, 60)
        st.stop(); w.cancel()
    t = st.revisits
    return {"mode": mode, "median_ms": statistics.median(lat) * 1000, "max_ms": max(lat) * 1000,
            "revisits_done": sum(x.status == "delivered" for x in t),
            "interruptions": sum(x.interruptions for x in t),
            "recomputed_prefill": sum(x.recomputed_prefill for x in t)}


if __name__ == "__main__":
    print("user answer time while revisits are being worked on (simulated model, 100 tokens/s)")
    for m in ("none", "naive", "preempt"):
        r = run(measure(m))
        print(f"{r['mode']:8s} median {r['median_ms']:6.0f} ms  max {r['max_ms']:6.0f} ms  "
              f"revisits done {r['revisits_done']}  interruptions {r['interruptions']}  "
              f"recomputed prefill tokens on resume {r['recomputed_prefill']}")
