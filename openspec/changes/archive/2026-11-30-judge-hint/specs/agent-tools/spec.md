## MODIFIED Requirements

### Requirement: Goal judge hint and extra rounds
Below the threshold the kernel SHALL feed a hint `[judge] not done yet: ...` as the next user message, from the decider's most likely option other than done and the calls. Unless an ask-the-user or named-program hint applies, it is named after not run yet, wrong tool or looping; after not run yet and wrong tool the agent gets at most 2 more tool rounds and one answer without tools, after looping only the answer.
Source: kernel/src/agent.rs ask, judge_turn, judge_hint, JUDGE_STEPS

#### Scenario: Missing action
- **WHEN** judge is on and the agent answered "rm /notes/a.txt" after only `ls /notes`, judged not run yet
- **THEN** the console shows the answer, the verdict and `[judge] not done yet: the requested action did not run. ...`, and the agent may call rm, which asks y/N as always

## ADDED Requirements

### Requirement: Goal judge ask-the-user hint
When the request and the earlier messages name no path and a call used a file or folder under /home or /notes, or a remember value the request does not contain, or when the decider's option is "only asked or answered", the hint SHALL tell the agent to ask the user what is missing, naming the guessed value if any, and the agent gets no more tool rounds, only the answer.
Source: kernel/src/agent.rs judge_hint, guessed

#### Scenario: Guessed target
- **WHEN** judge is on, the request is "change that number" and the agent read `/notes/numeri.txt`, judged not done
- **THEN** the hint is `[judge] not done yet: the request does not say which file or folder (the call used /notes/numeri.txt, ...). Do not call more tools: ask the user ...` and the next round is the answer without tools

### Requirement: Goal judge named-program hint
When the request names a run_wasm program (jq, sort, rg, sqlite3, lua, qjs, wc, uniq) that no call ran with run_wasm, and the decider's option is not run yet or wrong tool, the hint SHALL name that program and run_wasm; the agent keeps its 2 extra tool rounds.
Source: kernel/src/agent.rs judge_hint, PROGRAMS

#### Scenario: Named program
- **WHEN** judge is on, the request is "run jq .version on /demo/data.json" and the agent only read the file, judged not run yet
- **THEN** the hint names `jq` and run_wasm, and the agent may make up to 2 more tool calls
