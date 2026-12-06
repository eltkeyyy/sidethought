"""Real run against a local llama-server (--parallel 2).

1. Asks arithmetic questions without a calculator; wrong answers get a plain
   thumbs down ("that is wrong"), with no hint of the right result.
2. Two correct answers get a false thumbs down too (does the background table "fix" a
   correct answer into a wrong one? the external checker must catch that).
3. While the background table works, the user keeps chatting; answer times are compared
   with answer times while the background table is idle.
Writes a JSON report. Usage: python3 real_test.py URL OUT.json
"""
import asyncio
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sidethought import LlamaServerBackend, SideThought  # noqa: E402

URL, OUT = sys.argv[1], sys.argv[2]
random.seed(7)
TASKS = {}
for _ in range(8):
    a, b = random.randint(12000, 98999), random.randint(12000, 98999)
    TASKS[f"What is {a} * {b}? Answer with the number only."] = a * b
TASKS["What is the capital of Australia? One word."] = "Canberra"
TASKS["How many legs does a spider have? Number only."] = 8
CHAT = ["Give me one tip for sleeping better.", "Name a good book about history.",
        "What is a quick vegetarian dinner?", "Explain in one sentence what RAM is."]
CHAT_IDLE = ["Give me one tip for drinking more water.", "Name a good book about science.",
             "What is a quick breakfast idea?", "Explain in one sentence what a CPU is."]


def numbers(text):
    return {int(x.replace(",", "").replace(".", "")) for x in re.findall(r"\d[\d,\.]*\d|\d", text)}


def checker(q, a):
    want = TASKS.get(q)
    if want is None:
        return None
    if isinstance(want, int):
        return want in numbers(a)
    return want.lower() in a.lower()


async def main():
    be = LlamaServerBackend(URL, temperature=0.0, template_kwargs={"enable_thinking": False})
    st = SideThought(be, idle_seconds=1.0, chunk_tokens=32, checker=checker, answer_tokens=300,
                      system="You are a helpful assistant. Answer briefly.")
    report = {"answers": [], "idle_latency": [], "busy_latency": []}
    await st.user_message("Hello")                       # warm-up
    for q in CHAT_IDLE:                                     # baseline: background idle
        report["idle_latency"].append((await st.user_message(q))["first_s"])
    wrong, right = [], []
    for q in TASKS:
        ex = await st.user_message(q)
        ok = checker(q, ex["a"])
        report["answers"].append({"q": q, "a": ex["a"], "correct": ok})
        (right if ok else wrong).append(ex)
    for ex in wrong:
        st.feedback(ex["id"], -1, "That is wrong.")
    false_alarm = right[:2]
    for ex in false_alarm:
        st.feedback(ex["id"], -1, "That is wrong.")
    for ex in right[2:4]:
        st.feedback(ex["id"], +1)
    worker = asyncio.create_task(st.worker())
    t_start = time.monotonic()
    # user keeps chatting while the background table works
    for q in CHAT:
        await asyncio.sleep(3)
        if not any(t.status in ("open", "working") for t in st.revisits):
            break
        st.user_typing()
        report["busy_latency"].append((await st.user_message(q))["first_s"])
    while any(t.status in ("open", "working") for t in st.revisits) and time.monotonic() - t_start < 600:
        await asyncio.sleep(0.5)
    report["background_seconds"] = time.monotonic() - t_start
    # user confirms every improvement the checker accepted; rule tests follow
    for t in st.revisits:
        if t.status == "delivered":
            st.confirm_followup(t.id, bool(t.results.get("check_external")))
    t1 = time.monotonic()
    while any(r.status == "testing" for r in st.rules) and time.monotonic() - t1 < 300:
        await asyncio.sleep(0.5)
    st.stop(); worker.cancel()
    false_ids = {ex["id"] for ex in false_alarm}
    report["revisits"] = []
    for t in st.revisits:
        ex_id = next(e["id"] for e in st.history if e["q"] == t.question and e["a"] == t.answer)
        report["revisits"].append({
            "q": t.question, "old": t.answer, "false_alarm": ex_id in false_ids,
            "status": t.status, "attempts": t.attempts, "interruptions": t.interruptions,
            "chunks": t.chunks, "recomputed_prefill": t.recomputed_prefill,
            "diagnose": t.results.get("diagnose"), "improve": t.results.get("improve"),
            "check_model": t.results.get("check"), "check_external": t.results.get("check_external"),
            "rule": t.results.get("rule")})
    report["rules"] = [{"text": r.text, "status": r.status, "harmed": r.harmed} for r in st.rules]
    report["training_pairs"] = len(st.training_pairs())
    json.dump(report, open(OUT, "w"), ensure_ascii=False, indent=1)
    report["status"] = {s: sum(t["status"] == s for t in report["revisits"]) for s in
                        ("confirmed", "kept", "dropped", "delivered", "open", "working")}
    json.dump(report, open(OUT, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: report[k] for k in ("idle_latency", "busy_latency", "background_seconds",
                                              "training_pairs", "status")}))


asyncio.run(main())
