## Why
T109 (docs/research/GOAL_JUDGE_KERNEL.md): the goal judge flags most failed turns, but its retry hint fixes almost
none of them. T114 sorted the flagged turns the hint did not fix: most needed a question to the user or an answer
without a tool, or had the wrong tool or a guessed argument. One generic "make the right call" hint per choice sends
the agent back to the tools in all of these cases.

## What Changes
- The hint follows the decider's choice and the trace. When the choice is "only asked or answered", or the calls used
  a user file or folder or a remember value that the request (which names no path) and the earlier messages do not
  give, the hint asks the agent to ask the user what is missing, names the guessed value, and the agent gets no more
  tool rounds.
- A request that names a run_wasm program (jq, sort, rg, sqlite3, lua, qjs, wc, uniq) that no call ran gets a hint
  naming that program.
- Looping: the hint tells the agent to answer from the results, without more tool rounds.
- Safeguards unchanged: no judge after a decline, a destructive call or a repeated call; at most 2 extra tool rounds;
  a repeated call after a hint does not run.

## Impact
- kernel/src/agent.rs (judge_hint, guessed, judge_turn, ask), kernel/src/judge.rs (Verdict::why includes option E).
- Specs: agent-tools.
