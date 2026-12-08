# sidethought

**One model, two tasks: live self-improvement while you chat.**

**English** | [Deutsch](README.de.md)

Current work, problems found and how they were solved: [Progress log](PROGRESS.md)

sidethought lets a single local language model do two things at once. It talks
with you, and in the pauses it goes back over answers you marked as wrong and
works out better ones. As soon as you write again, the background work stops
and you get the model's full attention.

Works with an unmodified `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp).
Pure Python, no dependencies.

## Origin

sidethought came out of the work on [Anima](https://github.com/eltkeyyy/anima), a
local AI companion project. Anima keeps several working contexts ("tables") on
one model: the conversation always comes first, background work runs in the
pauses and stops instantly and without loss when the user writes. sidethought
takes this idea out of Anima as a general, standalone tool with two tables:
the conversation, and revisiting answers that were marked as wrong. Anima uses
an extended version of the same design.

## How it works

The server runs with two slots (`--parallel 2`). Each slot keeps its own
conversation state in memory.

- **Table 1 (slot 0), the conversation.** Answers you. Always has priority.
- **Table 2 (slot 1), the background table.** A thumbs down or a message like
  "that is wrong" puts the answer on a revisit list. Revisits are worked on
  only while you are idle:

```
user marks an answer as wrong
        │
        ▼
revisit list ── worked on only while the user is idle
        │
        ▼
1 diagnose   what exactly was wrong
2 improve    write a corrected answer
   └─ the earlier answer was right after all  →  "kept": say so, change nothing
3 check      external checker if available, otherwise the model's own verdict
4 rule       propose one general rule, or none
        │
        ▼
follow-up shown to the user  →  user confirms or rejects
        │
        ├─ confirmed: training pair released, rule goes to a regression test
        └─ rejected: revisit reopened with the new feedback (at most 2 attempts)
```

### Stopping without losing work

Background output is generated in small chunks (default 24 to 32 tokens). When
the user starts typing, the running request is cancelled by closing the HTTP
stream, which makes `llama-server` stop that slot. The text produced so far is
kept. Later the same prompt plus the partial text is sent again; because the
slot still holds this prefix in its prompt cache, only the remaining tokens are
computed.

## Fixed working memory

Each table has its own slot of fixed size. llama-server reserves the KV memory
of all slots once at start-up, so switching between the conversation and the
background table does not allocate anything. What can still allocate while
running is the server's host prompt cache (`--cache-ram`, `--cache-idle-slots`):
it copies slot states into newly requested RAM when slots are parked. On some
systems such allocations make the kernel compact or swap memory that the GPU
also uses, and the GPU driver pauses for seconds.

`MemoryPlan` makes this adjustable:

| Setting | Default | Meaning |
|---|---|---|
| `fixed` | on | reserve once at start-up, host cache off, nothing allocated while running |
| `slots` | 2 | number of slots (sidethought uses 0 and 1, at least 2) |
| `ctx_per_slot` | 8192 | size of each slot in tokens |
| `host_cache_mib` | 0 | host RAM cache for parked slot states, used when `fixed` is off |

```bash
python3 chat.py --server-args                       # prints the llama-server options
# --parallel 2 --kv-unified --ctx-size 16384 --cache-ram 0 --no-cache-idle-slots
python3 chat.py --server-args --fixed-memory off --host-cache-mib 4096 --slots 3 --ctx-per-slot 4096
```

At start-up `chat.py` compares the running server with the plan (`/props`,
`/slots`) and prints a warning if they differ.

Measured on the test system below, same task, one run each:

| | fixed memory (default) | host cache 8 GiB (llama-server default) |
|---|---|---|
| Kernel compaction stalls | 0 | 9 |
| Swapped out | 0 | 6.1 GiB |
| Background time for 4 revisits | 100 s | 143 s |
| Time to first token, background working | 0.72 to 1.38 s | 0.81 to 1.41 s |

Both runs produced the same results (2 wrong answers fixed, 2 false alarms kept).

## Safeguards against self-degradation

Models that grade and train on their own output without an outside signal tend
to get worse (see Related work). sidethought therefore follows these rules:

1. Revisits are created only from explicit user feedback, never from self-assessment.
2. The model's own verdict never promotes anything into rules or training data.
3. An external checker (tests, a calculator, a lookup) overrides the model's verdict.
4. If the earlier answer passes the checker, the revisit ends as "kept": the
   model does not give in to wrong feedback.
5. A proposed rule is tested against answers the user rated as good. The live
   conversation never sees a rule under test.
6. Without an external checker a rule stays on probation until switched on manually.
7. At most two attempts per revisit and a cap on active rules (default 20).

Training pairs (`prompt`, `rejected`, `chosen`) are exported only for revisits
the user confirmed. They are meant for later preference fine-tuning, which is
not part of this project.

## Quick start

```bash
# 1. llama-server with two slots (any chat model)
llama-server -m model.gguf --port 8080 $(python3 chat.py --server-args)

# 2. chat in the terminal
python3 chat.py --url http://127.0.0.1:8080 --state sidethought.json
```

In the chat, `/bad` marks the last answer as wrong and `/good` as right;
`/ok N` or `/no N` judges an improvement; `/revisits`, `/rules` and
`/export FILE` list and export.

Use from your own code:

```python
from sidethought import LlamaServerBackend, SideThought
st = SideThought(LlamaServerBackend("http://127.0.0.1:8080"), idle_seconds=3)
asyncio.create_task(st.worker())
st.user_typing()                      # call on the first key press
ex = await st.user_message("...")
st.feedback(ex["id"], -1, "the date is wrong")
for r in st.pending_followups(): ...
```

## Measurements

### Real run

Test system: AMD Ryzen 5 7600, 32 GB DDR5, AMD Radeon RX 6700 XT 12 GB (Vulkan),
llama.cpp b12977, Qwen4-35B-A3B (UD-IQ4_XS, mixture-of-experts weights in system
memory with a GPU expert cache), two slots, unified KV cache, 16k context,
thinking off, temperature 0. Script: `examples/real_test.py`, raw results in `results/`.

Task: 8 multiplications of two five-digit numbers (answer with the number only)
and 2 control questions. Every wrong answer got a plain "That is wrong." with no
hint. Two correct answers got the same false feedback. While the background
table worked, the user sent four further chat messages.

| | Result |
|---|---|
| Wrong answers | 1 of 10 |
| Fixed in the background and confirmed by the checker | 1 of 1 |
| False feedback on correct answers | 2 of 2 kept, answer unchanged |
| Interruptions of background work by the user | 4, resumed without loss |
| Tokens recomputed on resume | 73 in total |
| Time to first token for the user, background idle | 0.79 to 0.85 s |
| Time to first token for the user, background working | 0.20, 0.86, 0.87, 2.09 s |
| Background time for 3 revisits | 76 s |
| Rule from the fixed answer | passed regression test on 2 good answers |

Observations:

- In the diagnosis step the model first agreed with the false feedback ("is wrong;
  the correct answer is ..." followed by the same number) before recomputing.
  Without the checker and the "kept" rule, this tendency to give in would have
  produced wrong training data. In a first run, before the "kept" rule existed,
  exactly that happened: two pairs with identical rejected and chosen answers.
- One user request waited 2.09 s. Cancellation takes effect between tokens, but a
  prompt prefill that is already running on the server finishes first.
- One error in ten tasks is too small a sample to say how often errors get fixed.
  The run shows that the mechanism works end to end on a 12 GB card.

### Simulated scheduling

`tests/test_sidethought.py` uses a simulated model (100 tokens/s, both slots share
one compute unit). User answer time: 72 ms without background work, 137 ms when
the second slot simply runs in parallel, 76 ms with preemption.

## Tests

```bash
python3 -m pytest -q tests/
```

Ten tests: no revisit from positive feedback, full cycle with confirmation
gate, a bad rule rejected by the regression set, rules stay on probation without
a checker, lossless interruption, save and load, false feedback keeps the
correct answer, overlapping user messages keep the background paused, the
llama-server backend against a fake server (template call, slot pinning, resume,
stream closed on cancel), and the memory plan (server options, check against a
running server).

## Limits

- Small evaluation so far (see above).
- Without an external checker, quality depends on the user's confirmation.
- The terminal chat can only pause background work after Enter; graphical front
  ends should call `user_typing()` on the first key press.
- Fine-tuning on the exported pairs is not included.

## Related work

- Self-Refine, Madaan et al. 2023, [arXiv:2303.17651](https://arxiv.org/abs/2303.17651)
- Reflexion, Shinn et al. 2023, [arXiv:2303.11366](https://arxiv.org/abs/2303.11366)
- ExpeL, Zhao et al. 2023, [arXiv:2308.10144](https://arxiv.org/abs/2308.10144)
- Large Language Models Cannot Self-Correct Reasoning Yet, Huang et al. 2023, [arXiv:2310.01798](https://arxiv.org/abs/2310.01798)
- Sleep-time Compute, Lin et al. 2025, [arXiv:2504.13171](https://arxiv.org/abs/2504.13171)
- Self-Improvement Can Self-Regress, Lin 2026, [arXiv:2606.21090](https://arxiv.org/abs/2606.21090)
- Accumulated behavioral rules for coding agents, Aggarwal and Ghalaty 2026, [arXiv:2607.13091](https://arxiv.org/abs/2607.13091)
- llama.cpp server request priority proposal, [ggml-org/llama.cpp#32219](https://github.com/ggml-org/llama.cpp/pull/32219)

## License

MIT, see [LICENSE](LICENSE).
