# G2 batch job configs

These are the configs that the three G2-batch cluster jobs printed and hashed at start (each job also wrote
the sha256 of its `config.json` next to it). They are unmodified copies, kept so that every reported number
can be tied to the exact settings: model and revision, make seed, number of instances, hint and reminder
file, conditions and labels, instance groups with condition order, token and step limits, server settings.
Results: [../../results/g2-batch/README.md](../../results/g2-batch/README.md).

| File | Job | Stage | Make seed | Instances | Conditions | Reminder |
|---|---|---|---|---|---|---|
| `p-27b-push-8317.config.json` | 8317 | pilot (not a result) | 54040 | 30 | B, C2 | none |
| `f1-27b-push-8322.config.json` | 8322 | formal 1 | 64040 | 50 | B, R, C1, C2 | `g2_45` |
| `f2-27b-push-8326.config.json` | 8326 | formal 2 | 74040 | 50 | B, R, C1, C2 | `g2_45` |

All three: model Qwen3.8-27B-FP8, task Push only, agent temperature 0, thinking disabled, at most 30 steps,
512 reply tokens, one runner at a time, the same hint file in every condition. Each job also ran 3 check
episodes per condition on make seed 4040 before its analysed episodes; those are never analysed. The design
identifier in the configs is `g2-batch-2026-12-05-v1`.

`order.json` is the condition-order table of the whole batch. It lists every job the design registered,
including optional jobs that were never run (a third formal job and variants without C1); only the entries
`p-27b-push`, `f1-27b-push` and `f2-27b-push` were used. The copy in each of the three job folders is
byte-identical to this file (checked, 3 of 3). Groups of instances and condition order per group:

| Job | Group (instances) | Condition order |
|---|---|---|
| p-27b-push | 1 (0-14), 2 (15-29) | B, C2 then C2, B |
| f1 and f2 | 1 (0-12) | B, R, C2, C1 |
| f1 and f2 | 2 (13-25) | R, C1, B, C2 |
| f1 and f2 | 3 (26-37) | C1, C2, R, B |
| f1 and f2 | 4 (38-49) | C2, B, C1, R |

The hint and reminder file names in the configs (`llf_eval/texts/...`) refer to the files in
[../../feedback/g1/texts](../../feedback/g1/texts) (hint) and [../../feedback/g2/texts](../../feedback/g2/texts)
(reminders). The configs name cluster nodes only in `host_rule` (a node the 27B jobs must not use); they
contain no user names or paths. The node name is kept because the copies must stay byte-identical to the
configs of the job folders (their sha256 is registered). Each file was checked for non-ASCII text, email addresses and home-directory
paths before it was copied; none was found.

| File | sha256 (equals the job's `config.sha256`) |
|---|---|
| `p-27b-push-8317.config.json` | `209511e5d2925ec34e8c5be7cab24e8c9a4844250aa1f5587af6aefa232dee0b` |
| `f1-27b-push-8322.config.json` | `6c223b31552fdb4a1dd0fd0a7b1b0c7beb93914d933fbfac5e9144f0f8a9059d` |
| `f2-27b-push-8326.config.json` | `dded517a950bf07206d5e6041b4d0467a9f18c4ae989445bec1fd073a43b05b0` |
| `order.json` | `bb777f5b64ea736530a5fedc25381146acac15bbe056d6326ba8c791f4e020a6` |

The two formal config hashes are the ones registered before the formal stage (`6c223b31...` and
`dded517a...`). The job folders hold the same configs; `scripts/g2-batch/summarize.py` reads them from there
and lists them in `results/g2-batch/tables/raw_files.sha256`.
