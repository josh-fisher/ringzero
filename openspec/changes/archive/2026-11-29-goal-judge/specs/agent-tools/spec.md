## ADDED Requirements

### Requirement: Goal judge after a turn with tool calls
With judge on and the judge module loaded, when the model gives its final answer in a turn that ran at least one tool call, the kernel SHALL judge the turn once with the judge model; every verdict SHALL print a `[judge]` line and go to /proc/judge and the kernel log. With judge off no turn is judged.
Source: kernel/src/agent.rs ask, judge_turn; kernel/src/judge.rs judge, record

#### Scenario: Off by default
- **WHEN** the user did not type `!set judge on`
- **THEN** no turn is judged and no `[judge]` line is printed

#### Scenario: A plain answer
- **WHEN** judge is on and the model answers without any tool call
- **THEN** the turn is not judged

### Requirement: Goal judge state and readout
The judge SHALL read the T102 state (earlier messages with their calls, the request, every executed call with its result clipped to 240 characters, any `[agent]` y/N question with its answer, never the final answer) in the decider's state-first prompt with the T102 choice question. P(goal reached) = P(done) + P(only asked or answered); below the threshold (2B agent 0.749, other agents 0.353) the turn is not done.
Source: kernel/src/agent.rs judge_state; kernel/src/judge.rs QUESTION, judge, init

#### Scenario: Threshold of the 4B
- **WHEN** the agent model is the 4B q4
- **THEN** /proc/judge shows `threshold: 0.353`

### Requirement: Goal judge hint and extra rounds
Below the threshold the kernel SHALL print and feed the hint `[judge] not done yet: ...`, named after the most likely of not run yet, wrong tool and looping, as the next user message; the agent then gets at most 2 more tool rounds and one answer without tools.
Source: kernel/src/agent.rs ask, judge_turn, JUDGE_STEPS

#### Scenario: Missing action
- **WHEN** judge is on and the agent answered "rm /notes/a.txt" after only `ls /notes`, judged not run yet
- **THEN** the console shows the answer, the verdict and `[judge] not done yet: the requested action did not run. ...`, and the agent may call rm, which asks y/N as always

### Requirement: Goal judge skips risky turns
The judge SHALL NOT run on a turn in which the human declined a call, in which a call of rm, write_file, forget, poweroff or reboot ran, or in which the same call (name and arguments) ran twice; the last case is logged `[judge] skipped: a call repeated in this turn`.
Source: kernel/src/agent.rs ask, judge_turn, DESTRUCTIVE

#### Scenario: Write already done
- **WHEN** judge is on and a turn ran write_file
- **THEN** the turn is not judged and ends with the model's answer

### Requirement: No repeated call after a hint
After a hint, a call identical to one that already ran in the turn SHALL not run: its result is `error: not run: this exact call already ran in this turn. Answer the user now from the results above` and the next round is the answer without tools.
Source: kernel/src/agent.rs ask

#### Scenario: Repeat after the hint
- **WHEN** after a hint the model calls `ls(path=/notes)` again in the same turn
- **THEN** the call does not run and the agent answers without tools
