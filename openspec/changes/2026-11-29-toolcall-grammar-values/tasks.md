## 1. Code
- [x] 1.1 Grammar states Path (leading '/') and Val (set_setting value per key, shell::agent_value)
- [x] 1.2 AGENT_KEYS generated from the settings table Agent column; self tests of grammar and tool description
## 2. Measure
- [ ] 2.1 tooleval300 tune split on the 4B q4 and the 2B q8, against main
- [ ] 2.2 EVAL v2 dev split on both models, against main (the sealed test split is not run)
- [ ] 2.3 Prompt lines the grammar makes redundant: a variant without them on the tune split
- [ ] 2.4 Boot tests and rztest on both models
## 3. Docs
- [ ] 3.1 docs/research/TOOLCALL_GRAMMAR_RESULT.md, raw results in docs/spikes/toolgram/, CHANGELOG.md row
