# Specs

[spock](https://spock.leostera.dev) models of the protocols in datafox that are easy to
get subtly wrong. Each spec checks every behavior of small models, and each has bug models
that leave out one step the code takes, to show the check fails without it.

| Spec | What it checks |
|---|---|
| [`representation.spock`](representation.spock) | A recursive relation's table, kept by hash, as bits or as a matrix, planned and promoted, or given up when a row doesn't fit: each row once, every index agrees, and the fixpoint is the closure. |
| [`gpu_frontier.spock`](gpu_frontier.spock) | The GPU's double-buffered frontier and its counters, in batches: no write past a buffer, and every reachable node is found. |
| [`gpu_open.spock`](gpu_open.spock) | Opening the GPU in the background while evaluations ask for it: no evaluation is told there's no device when it opened, and every one gets an answer. |
| [`gpu_csr_cache.spock`](gpu_csr_cache.spock) | The GPU's cache of edge lists across evaluations, keyed by `Weak<Stored>`, while storages are cloned, dropped and given facts: no evaluation reads an edge list built from other rows. |

```sh
spock check specs/     # every model, and the bug models fail as expected
specs/trace.sh        # the real table's runs, checked against representation.spock
```

`specs/trace.sh` runs a test that drives `Table` and `Staged` through semi-naive
transitive closure on every graph of three nodes, from every representation, and checks
each run's trace with `spock trace`.
