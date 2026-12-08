# Progress log

**English** · [Deutsch](PROGRESS.de.md) · [Back to README](README.md)

What is being worked on, which problems came up and how they were solved. Entries are dated and backed by measurements where possible. Status labels: *solved*, *in progress*, *open*.

Last updated: 8 December 2026

## Currently in progress

| Topic | State |
| --- | --- |
| Larger evaluation with more tasks and more errors than the first run (1 error in 10 tasks) | planned |
| Experience from [Anima](https://github.com/eltkeyyy/anima), which uses an extended version of the same design | first live test there done; findings listed below |

## Problems and solutions

| Date | Problem | Solution | Result | Status |
| --- | --- | --- | --- | --- |
| 8 Dec 2026 | GPU pauses can have a second cause besides memory requested while running: model weights read through the Linux page cache (memory-mapped files) when the model does not fit in RAM completely. The kernel keeps reclaiming that cache, and on the test system the GPU driver paused meanwhile (found in Anima, where reading past the page cache reduced the pauses far more than fixed slots alone) | Not yet in sidethought. To be measured with llama-server: `--no-mmap` and `--mlock`. The fixed working memory stays, because it avoids allocations when switching tables; its own share of the effect has not been measured separately | | open |
| 8 Dec 2026 | Memory requested while running can stall the GPU: on the test system, parking work states in freshly allocated memory caused GPU pauses of several seconds (found in Anima). In llama-server the counterpart is the host prompt cache | `MemoryPlan`: slots of fixed size reserved once at start-up, host cache off; number of slots, slot size and the host cache are adjustable, and the running server is checked against the plan | same task with Qwen4-35B-A3B: fixed memory 0 compaction stalls, 0 pages swapped out, background work 100 s; default host cache (8 GiB) 9 compaction stalls, 6.1 GiB swapped out, background work 143 s. One run each | solved |
| 8 Dec 2026 | Two overlapping user requests: the first one to finish let the background resume while the second was still running | Count of active user requests; the background stays paused until the last one is done | new test | solved |
| 6 Dec 2026 | In a first run the model agreed with false feedback on correct answers. This produced two training pairs with identical rejected and chosen answers | Rule "kept": if the earlier answer passes the checker, the revisit ends without change; an external checker overrides the model's own verdict | second run: 2 of 2 false feedbacks kept, answer unchanged | solved |
| 6 Dec 2026 | Background work slowed the user's answers when both slots simply ran in parallel | Preemption: background output in small chunks, cancelled on the first key press, resumed later from the prompt cache | simulated: 76 ms with preemption against 137 ms in parallel (72 ms without background work); real run: 4 interruptions, 73 tokens recomputed in total | solved |
| 6 Dec 2026 | One user request waited 2.09 s: a prompt prefill already running on the server is not cancelled, only generation between tokens | Cause documented | other requests 0.20 to 0.87 s | open |
| 6 Dec 2026 | The terminal chat can only pause background work after Enter | Graphical front ends call `user_typing()` on the first key press | | open for the terminal chat |
| 6 Dec 2026 (found in Anima) | Several kinds of feedback on the same answer (thumbs down plus a comment) created several follow-ups, and the model replied to itself | In Anima: at most one follow-up per answer, no follow-up if the matter has already been settled in the conversation | no repetition in follow-up tests | solved in Anima; transfer to sidethought planned |
