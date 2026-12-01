# 0.1.2 release checks: upgrade from a 0.1.1 disk, tool-call smoke run

Run on 2026-12-01 on the Linux build box, QEMU/KVM, 6 guest cores, one VM at a time under the VM lock, on the files
of `tools/release.sh 0.1.2` (`build/release-0.1.2`, branch release-0.1.2 at 0a32110). These are the two checks that
docs/BETA.md lists as not run for 0.1.2.

## Upgrade from a 0.1.1 disk

Setup: the published 0.1.1 files (`ringzero-0.1.1-disk.img.xz` from the v0.1.1 GitHub release,
`ringzero-0.1.1-2b-q8.iso` from Hugging Face, both checked against the release's `SHA256SUMS`). One 0.1.1 session on
the 0.1.1 disk: `/remember dog_name Pixel`, `/remember favourite_number 4711`,
`!write /home/boiler.txt the boiler service is booked for March 3 with Rossi Impianti`,
`/index add The backup job runs nightly at 02:00 with restic to a Backblaze bucket.`, `!set temperature 0.7`,
`!set rounds 5`, 90 s idle (the index saved 42 entries, `/home/boiler.txt` embedded), `!poweroff` (hibernation
image written). Then the 0.1.2 2B (6G) and 4B (8G) ISOs each booted a separate copy of that disk, and the 2B copy was
booted a second time.

| # | Check | 2B q8 | 4B q4 | Evidence |
|---|---|---|---|---|
| 1 | Boot succeeds | **pass** | **pass** | banner `0.1.2 beta`; 2B `SELFTEST PASS`, 4B `SELFTEST n/a` (the golden is the 2B) and prompt reached; no fault |
| 2 | Data survives | **pass** | **pass** | `/home/boiler.txt` intact; `/facts` lists both facts with their 0.1.1 times; `/agentd` `journal 3 records, 2 facts`; `index: loaded 42 entries ..., no re-embedding` |
| 3 | Index upgrade as documented | **pass** | **pass** | `index: version 1 had no dates: 7 file chunks dated by their file's mtime, 2 facts by their record, 33 other entries by the boot date`; `/demo/people.csv` re-cut by rows (5 chunks); next idle save `saved 48 entries`. Second 2B boot: no `version 1` line, `loaded 48 entries`, boot cache hit, hibernation resumed (state hash same as saved) |
| 4 | Settings as documented | **pass** | **pass** | `!set` values live only in the hibernation image (settings spec), and the notes say a hibernated 0.1.1 session is not resumed: `hib: image ... not resumed (key differs ...), fresh conversation`, so temperature and rounds start at their defaults. Boot cache rebuilt once (`boot cache: miss ... prefilling 1915 tokens`, then `written`). The temperature value itself was not read back (no readout command) |
| 5 | Recall finds an old record | **pass** | **pass** | `/search how are my files backed up?` -> 1. the 0.1.1 `/index add` note (cos 0.536); `/search when is the boiler service?` -> 1. `[/home/boiler.txt]` (cos 0.738); `/search dog Pixel` -> 1. `[fact] dog_name: Pixel` (cos 0.816); the agent answers "what is my dog called?" with "Your dog is called Pixel." |
| 6 | Judge off | **pass** | **pass** | `/proc/judge`: `judge: off`, `turns judged: 0`; thresholds 0.749 (2B), 0.353 (4B) |
| 7 | Crash dump directory | **pass** | **pass** | no fault happened, so nothing is created, as the unix-tree spec says (the dump is written only at the boot after a faulted one): `!ls /var/lib/ringzero/crash` -> `not found`, no `crash:` log line; `/var/lib/ringzero` holds `mem/`, `layout`, `bootsnap.bin`, `hib/` |

Notes: `/index add` notes from 0.1.1 have no record of their own, so they take the date of the first 0.1.2 boot (the
log says so). After the agent turn the 2B consolidation printed a tool call instead of an `EPISODE` line and saved
no episode; the 4B saved one. Not an upgrade problem.

## Tool-call smoke run, 2B q8

The sealed test (docs/research/SEALED_TEST_012.md) is the ds2 EVAL in the OS, so the smoke run uses the same harness
on its first chunk: `tools/toolds2/run-eval.sh` with `docs/spikes/toolds2/eval_test.jsonl` items 0..199 (SLOT 200,
grammar on, confidence on, temperature 0, fixtures seeded on a copy of the release disk), on
`ringzero-0.1.2-2b-q8.iso`, 6G guest, 6 cores, 24 min. Scored with `tools/lora2b/sealed.py` against the sealed v2 arm's
chunk 0 (`2bv-test-0.json`, the model the 2B edition ships, `2b382359...1a894a51`).

| 2B q8, sealed items 0..199 | sealed v2 (T119) | release ISO |
|---|---:|---:|
| first call right | 176/200 = 88.0% | 176/200 = 88.0% |
| fully right | 176/200 = 88.0% | 176/200 = 88.0% |
| turn outcome | 176/200 = 88.0% | 176/200 = 88.0% |
| exact args | 146/146 | 146/146 |
| unasked writes | 7/144 | 7/144 |
| wrong y/N handling, crashes | 0, 0 | 0, 0 |

Paired by item: 0 wins, 0 losses on every metric. The release ISO reproduces the sealed run item for item on this
chunk (88.0% against 88.5% on all 722 items). This chunk is a re-run of sealed items for a regression check, not a new
measurement: nothing was tuned on it.

**pass**. The tooleval M45 run on the 4B (INFO.md, Releases, step 3) was not run.
