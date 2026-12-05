# Learned-dynamics feedback: results

Code and method: [scripts/learned-feedback](../../scripts/learned-feedback/README.md). Every cell is successes /
episodes on evaluation seeds 1–30 (one episode per seed, at most 30 steps), and in brackets the mean number of
steps over the successful episodes. Models: Gemini `gemini-3.5-flash-lite` (API) and `qwen2.5:7b` (Ollama, 4-bit).
`original` = the env's own feedback and instruction. Snapshot: 2026-12-05 23:59; raw logs are not in git.

## Strict levels (hand-insert v4, assembly v2): compare levels here

| Task / model | original | action | direction | facts |
|---|---|---|---|---|
| hand-insert / Gemini | 18/30 (21.3) | 30/30 (6.0) | 30/30 (6.7) | 30/30 (6.5) |
| hand-insert / qwen2.5:7b | 23/30 (9.0) | queued | running: 7/17 | 6/30 (8.5) |
| assembly / Gemini | 3/30 (22.3) | 30/30 (6.4) | 30/30 (6.6) | 4/30 (13.2) |
| assembly / qwen2.5:7b | 6/30 (8.0) | queued | 22/30 (7.0) | 0/30 |

Assembly `facts`: in carry, Gemini aimed the hand at `peg_pos` itself in 28/30 episodes instead of the
placement point 0.12 to its +x side, so the wrench hit the peg and fell; `direction` (the relative move) fixes it.

## Pick-place (program v1, same level rule)

| Model | original | action | direction | facts |
|---|---|---|---|---|
| Gemini | queued | queued | running: 2/2 | 30/30 (4.7) |
| qwen2.5:7b | queued | queued | queued | queued |

## Earlier programs (hand-insert v3, assembly v1): levels NOT comparable across tasks

Assembly v1 stated the placement coordinates and step commands at every level, so its `direction` and `facts`
were close to `action`.

| Task / model | action | direction | facts |
|---|---|---|---|
| hand-insert / Gemini | 30/30 (5.3) | 30/30 (6.5) | 27/30 (7.2) |
| hand-insert / qwen2.5:7b | 30/30 (5.5) | 11/30 (9.0) | 8/30 (6.7) |
| assembly / Gemini | 30/30 (6.7) | 30/30 (6.3) | 30/30 (6.1) |
| assembly / qwen2.5:7b | 30/30 (6.5) | 30/30 (5.7) | 30/30 (5.2) |
