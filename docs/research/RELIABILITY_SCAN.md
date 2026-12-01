# Reliability scan: techniques for a small on-device tool-calling agent (2026-12-01)

A web scan of recent papers and write-ups. It looks for ways to make the systemist models more reliable after
0.1.2: sealed turn outcome is 88.5% for the 2B and 92.7% for the 4B. The remaining failures are unasked writes,
chained requests, asking when information is missing, and shell-only settings. Several sources are recent
single-lab preprints without replication; their numbers are the authors' own.

Already tried in ringzero and not repeated here: few-shot examples in the system prompt (T115), stricter grammar
values (T98), the end-of-turn judge and hint (T109/T114), RFT with a verifier reward (T111), an LLM rerank of
memory hits (T123), and the embedder fine-tune (T75).

## Picked for experiments

| # | Idea | Evidence | Task |
|---|---|---|---|
| 1 | Gate before the turn, not judge after: the tuned 0.8B classifies the request (question / change / missing information), and for questions the grammar hides the write tools; a wrong gate falls back to a confirmation, not a hard block | 1.5B: 0/48 to 6/48 when shown a filtered tool list instead of every tool (arXiv 2608.23078); a grammar over tool names cost up to 29.5 points of correct no-call answers on 0.6-4B models (arXiv 2608.13959), so a plain-answer or ask branch must stay reachable | T126 |
| 2 | An `intent` field (`query`, `change`, `ask`) emitted by the grammar before the tool name, restricting which tools can follow | reason-first output 86.7% to 100% on 30 items (flaviocopes.com/structured-outputs-few-shot); grammars that leave room to reason up to +10 points (arXiv 2502.09061) and +27% (arXiv 2601.07525) | T126 |
| 6 | Nullable arguments, so "not given" becomes `null` and the runtime asks; the probability margin on the intent token as a second trigger to ask | non-nullable field: "" in 10/10, nullable: `null` in 10/10 (flaviocopes.com); uncertainty over tool parameters: When2Call 36.5% to 65.2% at 3B (arXiv 2511.08798) | T126 |
| 5 | Memory work at `remember` time: the LLM writes 2 to 4 likely questions and the extracted facts per note as extra keys; the `Instruct:` query prefix of Qwen3-Embedding; BM25 merged with the vector ranking (reciprocal rank fusion) | fact-augmented keys +9.4% recall@k (arXiv 2410.10813); index-time question generation up to +45 points, self-reported (arXiv 2607.29402); query instruction +1 to 5% (Qwen3-Embedding-0.6B model card) | T127 |
| 4 | Training data with near-miss declines ("cores?" answered with a read, no write) and no-call variants, with a plain fine-tune control, rather than preference or RL objectives | RL without no-call data cut BFCL irrelevance detection by 26 and 32 points on 1-2B models, while decline turns kept it (NeurIPS 2026, poster 171213); DPO was no better than a fine-tune control (arXiv 2610.35981), while When2Call (arXiv 2504.18851) found preference training better at 4B: the evidence conflicts | T128 |

Also noted, not scheduled: single-turn "tool programs" for chained requests, where later calls reference earlier
results. With Qwen3-4B LoRA, task success rose from 53% to 99% in distribution and from 52% to 81% held-out
(arXiv 2610.35981). Effort is medium, because the grammar and the executor both change.

## Not for ringzero

- MemoRAG / MeMo (arXiv 2605.15156): it trains a separate memory model offline (a 14B memory model and a 32B
  question generator), so new data means retraining. ringzero writes memory continuously. Its useful idea,
  pre-generated questions, is row 5.
- Batch-invariant kernels: the nondeterminism they fix comes from changing batch size in a serving system. The
  single-stream engine with a fixed reduction order is already deterministic.
- HyDE and query rewriting at query time: the same latency problem as the T123 rerank.
- Self-consistency voting: at temperature 0 it needs k perturbed passes on a CPU engine, and detection is not
  the bottleneck (the judge already detects failures well).
- Plain DPO/KTO against unasked writes: no gain over a fine-tune control in one study.

## Measurement note

pass^k is meaningless at temperature 0 with identical inputs. Measure consistency over paraphrases instead:
ReliabilityBench fell from 96.9% to 88.1% under small rewordings (arXiv 2601.06112). The sealed split of
EVAL v2 is used up. New experiments measure on dev and on the multi-step benchmark (T125).
