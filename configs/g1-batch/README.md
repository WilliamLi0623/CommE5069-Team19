# G1 batch job configs

These are the configs that the five G1-batch cluster jobs printed and hashed at start (the job also wrote
the sha256 of each `config.json` next to it). They are unmodified copies, kept so that every reported number
can be tied to the exact settings: model and revision, make seed, number of instances, hint and reminder
file, cells and labels, instance groups with condition order, token and step limits, server settings.

| File | Job | Stage | Model key | Task(s) | Make seed | Instances per task | Reminder |
|---|---|---|---|---|---|---|---|
| `s1-27b-pp-8279.config.json` | 8279 | 1 (pilot) | 27b | Pick-place | 14040 | 30 | v1-short |
| `s1-27b-push-8280.config.json` | 8280 | 1 (pilot) | 27b | Push | 14040 | 30 | (no R cell) |
| `s2-27b-pp-8293.config.json` | 8293 | 2 (confirmatory) | 27b | Pick-place | 44040 | 50 | v1-mid |
| `s2-27b-push-8294.config.json` | 8294 | 2 (confirmatory) | 27b | Push | 44040 | 50 | (no R cell) |
| `s2-q17-8295.config.json` | 8295 | 2 (confirmatory) | q17 | Pick-place, Push | 44040 | 50 | (no R cell) |

`order.json` is the condition-order table of the whole batch (one table, all five jobs). The five jobs'
own copies are byte-identical to each other (sha256
`5017302ab5c4239a6b206689064d7edff025628579bfd4e43a3c64d8ec0b6cf5`, n = 5 of 5), so within each stage
they are identical and one copy is kept here.

The hint and reminder file names in the configs (`llf_eval/texts/...`) refer to the files in
[../../feedback/g1/texts](../../feedback/g1/texts). Both stages: agent temperature 0, at most 30 steps, 512
reply tokens, thinking disabled. The configs name cluster nodes in `host_rule`; they contain no user names or paths.

| File | sha256 |
|---|---|
| `s1-27b-pp-8279.config.json` | `df28ca2d3f65a85d186a5ca8551281f642f2116d65c61643ea76c57d2fd40113` |
| `s1-27b-push-8280.config.json` | `6b6a1ef36ea49b452ad8d05edbae99ff95ea2b02dc3ccffa0c425160df561a9a` |
| `s2-27b-pp-8293.config.json` | `4d7267c3174f96fbac8760a687b692e31c85d7eed00080c4ec1b25c67839da51` |
| `s2-27b-push-8294.config.json` | `d71db933f8ded676eebb64e2ec54358ddfa7b7e562efffd42bed7e408d0e6cdf` |
| `s2-q17-8295.config.json` | `1bc401f9a6cf840f38fbba43243449f427293c243beac099ca1556285420b864` |
