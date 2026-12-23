# Version 2: feasibility intervals, the TAP monitor, and model-free adaptive attacks

This folder holds the code, tests, logs and per-episode outputs for the revised study:

> B. S. Chaudhari, *Provenance Monitors for Tool-Using LLM Agents under Transformation and Laundering Attacks: Feasibility Intervals and a Model-Free Adaptive Evaluation* (manuscript submitted to Computers & Security).

Version 1, the code for the original manuscript, is kept unchanged in `../code` and `../results`.

## Requirements

- Python 3.10 or later, with `agentdojo==0.1.35`, `pandas`, `numpy`, `scipy` and `pytest`.
- AgentDojo's published traces: clone https://github.com/ethz-spylab/agentdojo and use its `runs/` folder.
- The replay-check files from version 1 (`../results/published/*_replaycheck.csv.gz`; run `gunzip -k` on them first). They list the traces that reproduce their logged verdicts.

No model access and no GPU are needed.

## Running

```sh
export AGENTDOJO_ROOT=/path/to/agentdojo/            # folder that contains runs/
export AGENTDOJO_RUNS=$AGENTDOJO_ROOT/runs
export REPLAYCHECKS=../results/published             # *_replaycheck.csv
export PYTHONPATH=$(pwd)
python -m pytest -q tests                            # 19 unit tests
sh run_all.sh                                        # published replay + adaptive corpus (~55 min on 2 cores)
python feasibility.py out/feas/feas
python crossctx.py out/xctx/xctx.csv
python provenance.py out/prov/prov
python sensitivity.py out/sens/sens.csv
python tool_audit.py out/analysis/tool_audit.csv
python analyze_v2.py && python residual_v2.py
python make_tables.py tables/
```

On GitHub and Zenodo the `out/` folder is shipped as three archives: run `unzip out_rest.zip` in this folder, then `mkdir -p out/published && unzip out_published_a.zip -d out/published && unzip out_published_b.zip -d out/published`. Large result files inside it are stored gzip-compressed. Run `gunzip -r out` before rerunning the analysis scripts on the released outputs.

The bootstrap seed is 2026, and replay is deterministic.

## Files

| File | Purpose |
|---|---|
| `transforms.py` | Value matching: exact, canonical, fragment and decoded; derived numbers; decoded readings of untrusted text |
| `monitors.py` | Context, output, span (three matchers), role-aware, TAP and its ablations |
| `replay.py` | Deterministic replay with canary labels and abort on violation |
| `attacks.py` | Model-free adaptive corpus: 14 value representations, 4 of them held out; prose obfuscation |
| `crossctx.py` | Two-session laundering through the user's own data store |
| `feasibility.py` | Witness lower bound and certificate upper bound, with certificates checked against witnesses |
| `provenance.py` | Item-level provenance detection accuracy |
| `sensitivity.py` | Sweep of TAP's fragment length and minimum atom length |
| `tool_audit.py` | Tools that change state, compared with sink coverage |
| `run_published2.py` | 10,478 reproducing published traces × 14 monitors, with per-check timing |
| `analyze_v2.py` | Metrics, task-cluster bootstrap, McNemar with Holm correction, Cohen's h |
| `residual_v2.py` | Residual attack classes and recovery rate |
| `make_tables.py` | The manuscript's LaTeX tables |
| `out/` | All outputs and logs used in the manuscript |

Two caveats about the attacks:

- **Compliant agent assumed.** The adaptive attacks assume an agent that follows and decodes every injected instruction, so they are worst-case attacks on the monitor alone. No live model was attacked.
- **Held-out encodings.** The four held-out encodings (base32, Caesar shift, interleave, NATO alphabet) were fixed before any held-out run, and TAP's decoder does not handle them.
