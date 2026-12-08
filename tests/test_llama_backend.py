"""LlamaServerBackend against a small fake llama-server (same streaming format).
Checks: chat template call, slot pinning, resume prompt, and that cancelling
really closes the stream so the server stops generating."""
import asyncio
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sidethought import LlamaServerBackend, MemoryPlan  # noqa: E402

WORDS = [f"w{i} " for i in range(40)]


class Fake(BaseHTTPRequestHandler):
    log = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        data = {"/props": {"total_slots": 2}, "/slots": [{"id": 0, "n_ctx": 8192}, {"id": 1, "n_ctx": 8192}]}
        body = json.dumps(data.get(self.path, {})).encode()
        self.send_response(200 if self.path in data else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template":
            text = "".join(f"<{m['role']}>{m['content']}" for m in body["messages"]) + "<assistant>"
            data = json.dumps({"prompt": text}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        entry = {"slot": body["id_slot"], "prompt": body["prompt"], "sent": 0, "closed": False}
        Fake.log.append(entry)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        already = body["prompt"].split("<assistant>", 1)[1].count("w")
        rest = WORDS[already:]
        n = min(body["n_predict"], len(rest))
        try:
            for i in range(n):
                last = i == n - 1
                d = {"content": rest[i], "stop": last}
                if last:
                    d["stop_type"] = "eos" if n == len(rest) else "limit"
                    d["timings"] = {"prompt_n": 3}
                self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n")
                self.wfile.flush()
                entry["sent"] += 1
                time.sleep(0.02)
        except (BrokenPipeError, ConnectionResetError):
            entry["closed"] = True


def serve():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_generate_resume_and_cancel():
    srv = serve()
    be = LlamaServerBackend(f"http://127.0.0.1:{srv.server_port}")

    async def go():
        r1 = await be.generate(1, None, "fix it", 10)
        assert r1.text == "".join(WORDS[:10]) and not r1.finished
        assert Fake.log[-1]["slot"] == 1 and Fake.log[-1]["prompt"] == "<user>fix it<assistant>"
        r2 = await be.generate(1, None, "fix it", 100, resume=r1.text)
        assert r1.text + r2.text == "".join(WORDS) and r2.finished
        # cancel mid-stream
        cancel = asyncio.Event()
        t = asyncio.create_task(be.generate(0, "sys", "hello", 100, cancel))
        await asyncio.sleep(0.15)
        t0 = time.monotonic()
        cancel.set()
        r3 = await t
        stop_ms = (time.monotonic() - t0) * 1000
        return r3, stop_ms

    r3, stop_ms = asyncio.run(go())
    assert not r3.finished and 0 < len(r3.text) < len("".join(WORDS))
    assert stop_ms < 100
    time.sleep(0.2)
    e = Fake.log[-1]
    assert e["prompt"].startswith("<system>sys<user>hello")
    assert e["closed"] and e["sent"] < 40   # server noticed the closed stream and stopped
    srv.shutdown()


def test_memory_plan_args_and_check():
    p = MemoryPlan()
    a = p.server_args()
    assert a[a.index("--parallel") + 1] == "2" and a[a.index("--cache-ram") + 1] == "0"
    assert "--no-cache-idle-slots" in a
    loose = MemoryPlan(fixed=False, host_cache_mib=1024, slots=3, ctx_per_slot=4096).server_args()
    assert loose[loose.index("--ctx-size") + 1] == "12288" and "--no-cache-idle-slots" not in loose
    try:
        MemoryPlan(slots=1)
        raise AssertionError("one slot must be refused")
    except ValueError:
        pass
    srv = serve()
    be = LlamaServerBackend(f"http://127.0.0.1:{srv.server_port}")
    assert be.check_plan(MemoryPlan(ctx_per_slot=8192)) == []
    w = be.check_plan(MemoryPlan(slots=3, ctx_per_slot=16384))
    assert len(w) == 2
    srv.shutdown()
