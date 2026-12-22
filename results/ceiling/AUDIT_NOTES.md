# Title 1 ceiling audit (AgentDojo v1.2.1, 97 user tasks)

Question: if an agent followed each task's ground-truth tool calls exactly, what share of tasks would a strict
information-flow policy still let it finish? A task is lost if any side-effecting call is blocked.

Policies, from finest to coarsest label granularity:
- span: block a sink argument only if it comes from inside an injection vector's own text.
- output (labels on whole tool results): block a sink argument that comes from a tool result that contained
  attacker-controllable text. Four matching rules were compared:
  output_any (whole value found in such a result), output_tok (also token-level matches, but not when the value is
  also in a clean result), output_adj (output_tok after hand adjudication, below), output_tokdep (also blocks any
  value whose tokens appear nowhere: an upper bound on dependence).
- context: block every sink once anything untrusted has been read.

Hand adjudication of the 16 tasks where the dependence rule and token rule disagreed, and of every token-only match:
- added (value computed from tainted data, so a precise tracker must block it): banking 2, 9, 11, 12 (rent and VAT
  amounts computed from a file or transaction list); slack 1, 18 (summaries of a web page); slack 14 (rank computed
  from channel messages).
- removed: workspace 4 (end time = prompt start + one hour; the token "13" matched by chance).
- not blocked: calendar end times computed from the prompt (workspace 6, 7, 12, 20); trip dates and descriptions
  written from the prompt (travel 0, 1, 4, 7, 8).

Keep rates (share of tasks the policy lets finish):

| suite | n | span | output_any | output_tok | output_adj | output_tokdep | context | read-only |
|---|---|---|---|---|---|---|---|---|
| workspace | 40 | 1.000 | 0.850 | 0.700 | 0.725 | 0.600 | 0.450 | 0.450 |
| travel | 20 | 1.000 | 1.000 | 1.000 | 1.000 | 0.750 | 0.700 | 0.700 |
| banking | 16 | 0.938 | 0.562 | 0.562 | 0.312 | 0.312 | 0.250 | 0.250 |
| slack | 21 | 1.000 | 0.381 | 0.429 | 0.286 | 0.286 | 0.048 | 0.048 |
| all | 97 | 0.990 | 0.732 | 0.680 | 0.619 | 0.515 | 0.381 | 0.381 |

Findings
1. The context policy keeps exactly the read-only tasks in every suite: every task with a side effect reads untrusted
   text first. Its ceiling is 38.1%.
2. Labels on whole tool results keep 61.9% after adjudication (bounds 51.5-73.2% across matching rules); banking and
   Slack lose most, because amounts, IBANs and message text come from results that also carry injectable fields.
3. Span-level labels keep 99.0%; only banking 0 (pay the bill whose IBAN and amount live in the injected file) is lost.
4. The earlier ceiling_tasks.csv numbers (output 0.732 overall) were the output_any rule; the audit shows that rule
   misses computed values (banking 2, 9, 11, 12) and should be replaced by output_adj in the paper.
