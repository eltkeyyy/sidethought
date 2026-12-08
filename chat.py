"""Terminal chat with sidethought, against a local llama-server (--parallel 2).

    python3 chat.py --url http://127.0.0.1:8080 [--state sidethought.json]

Commands:
    /bad [text]     thumbs down on the last answer (optional: what was wrong)
    /good           thumbs up on the last answer (becomes part of the regression set)
    /ok N           confirm the improved answer of revisit N
    /no N [text]    reject the improved answer of revisit N
    /revisits       list revisits
    /rules          list rules
    /rule N on|off  switch a rule manually (for rules no checker can test)
    /export FILE    write confirmed training pairs (JSONL)
    /quit

The background table works while you are idle. A plain terminal only reports a
line after Enter, so background work pauses from the moment a line arrives until
the answer is done; graphical front ends should call user_typing() on the first
key press.
"""
import argparse
import asyncio
import sys

from sidethought import LlamaServerBackend, MemoryPlan, SideThought


def show_followups(st):
    for t in st.pending_followups():
        print(f"\n[revisit {t.id}] I looked at my answer to \"{t.question[:60]}\" again.")
        print(f"[revisit {t.id}] {t.results.get('improve', '')}")
        if t.results.get("rule"):
            print(f"[revisit {t.id}] proposed rule (on probation): {t.results['rule']}")
        print(f"[revisit {t.id}] /ok {t.id} to confirm, /no {t.id} to reject\n")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--state", default=None, help="JSON file to keep revisits and rules between runs")
    ap.add_argument("--idle", type=float, default=3.0, help="seconds of silence before the background table starts")
    ap.add_argument("--no-thinking", action="store_true", help="pass enable_thinking=false to the template")
    ap.add_argument("--slots", type=int, default=2, help="number of server slots (fixed memory plan)")
    ap.add_argument("--ctx-per-slot", type=int, default=8192, help="size of each slot in tokens")
    ap.add_argument("--fixed-memory", choices=("on", "off"), default="on",
                    help="on: reserve slot memory once at start-up, no host cache while running")
    ap.add_argument("--host-cache-mib", type=int, default=0, help="host RAM cache when --fixed-memory off")
    ap.add_argument("--server-args", action="store_true", help="print llama-server options for this plan and exit")
    a = ap.parse_args()
    plan = MemoryPlan(fixed=a.fixed_memory == "on", slots=a.slots, ctx_per_slot=a.ctx_per_slot,
                      host_cache_mib=a.host_cache_mib)
    if a.server_args:
        print(" ".join(plan.server_args()))
        return
    be = LlamaServerBackend(a.url, template_kwargs={"enable_thinking": False} if a.no_thinking else None)
    for w in be.check_plan(plan):
        print(f"[memory plan] {w}")
    st = SideThought(be, idle_seconds=a.idle)
    if a.state:
        try:
            st.load(a.state)
        except FileNotFoundError:
            pass
    worker = asyncio.create_task(st.worker())
    last = None
    loop = asyncio.get_running_loop()
    while True:
        show_followups(st)
        line = (await loop.run_in_executor(None, sys.stdin.readline))
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        cmd, _, rest = line.partition(" ")
        if cmd == "/quit":
            break
        elif cmd == "/bad" and last is not None:
            t = st.feedback(last["id"], -1, rest)
            print(f"[revisit {t.id} created, I will look at it again when you are idle]")
        elif cmd == "/good" and last is not None:
            st.feedback(last["id"], +1)
        elif cmd in ("/ok", "/no"):
            n, _, text = rest.partition(" ")
            st.confirm_followup(int(n), cmd == "/ok", text)
        elif cmd == "/revisits":
            for t in st.revisits:
                print(f"  {t.id}: {t.status:9s} step {t.step} attempts {t.attempts}  {t.question[:50]}")
        elif cmd == "/rules":
            for i, r in enumerate(st.rules):
                print(f"  {i}: {r.status:9s} {r.text}")
        elif cmd == "/rule":
            n, _, onoff = rest.partition(" ")
            st.activate_rule(int(n), onoff.strip() != "off")
        elif cmd == "/export":
            print(f"[{st.export_training_pairs(rest)} confirmed pairs written]")
        else:
            st.user_typing()
            last = await st.user_message(line)
            print(last["a"].strip())
        if a.state:
            st.save(a.state)
    st.stop()
    worker.cancel()
    if a.state:
        st.save(a.state)


if __name__ == "__main__":
    asyncio.run(main())
