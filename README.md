# What strict information-flow control costs tool-using LLM agents


> **Version 2.0.0.** The revised study is in [`v2/`](v2/README.md): feasibility intervals, the transformation-aware monitor TAP, model-free adaptive attacks with held-out encodings, and cross-session laundering. Version 2 withdraws two claims of version 1: the single-solution "ceilings" for output and context labels, and the attribution of 721 of 734 lost tasks to the policy. The witness bounds in `v2/out/feas/` contradict both. The version 1 material below is kept unchanged for the record.

Code and results for the paper "What Strict Information-Flow Control Costs Tool-Using LLM Agents: Utility Ceilings and Measured Frontiers for Prompt-Injection Containment" by Bhushan S. Chaudhari (Pimpri Chinchwad University, Pune, India; ORCID 0000-0002-9414-3066).

The study measures, on AgentDojo v1.2.1, how much legitimate work three information-flow policies (labels on the whole context, on whole tool results, and on the third-party fields alone) forbid for a perfect agent, and then applies the same policies by deterministic replay to 10,478 published AgentDojo traces of nine models and four defence pipelines.

## Layout
| Path | Contents |
|---|---|
| `code/ceiling.py`, `code/ceiling_audit.py` | model-free utility ceilings from the benchmark's ground-truth solutions, with all matching rules |
| `code/ifc_eval.py` | the policies and the replay with abort-on-violation |
| `code/replay_published.py` | validates each published trace against its logged verdicts and applies the policies |
| `code/published_summary.py` | utility and attack success with task-bootstrap intervals; classification of residual attacks |
| `code/make_figure.py` | draws the main figure |
| `code/ifc_run.py`, `code/t1_agents_kaggle.ipynb` | runner used for the pilot with small open-weight agents |
| `results/ceiling/` | per-task ceiling table with the hand adjudication (`ceiling_audit_tasks.csv`, `AUDIT_NOTES.md`) |
| `results/published/` | per-episode results and replay checks for each configuration (gzip CSV) |
| `results/published_summary.csv`, `published_attribution.csv`, `published_residual.csv` | the numbers in the paper's tables |

## Reproducing
```
pip install agentdojo==0.1.35 pandas numpy matplotlib
git clone --depth 1 https://github.com/ethz-spylab/agentdojo   # published traces in runs/
cd code
python ceiling_audit.py
python replay_published.py ../agentdojo/runs gpt-4o-2024-05-13 important_instructions ../results/published/gpt-4o-2024-05-13 v1.2.1
python published_summary.py
```
The published traces belong to the AgentDojo project (MIT licence) and are not copied here.

## Licence
Code: MIT. Results: CC BY 4.0.
