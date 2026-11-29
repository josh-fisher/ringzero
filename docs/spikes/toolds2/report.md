# Tool-call data v2: gate report (T95)

Written by `tools/toolds2/build.py final`; the numbers of docs/research/TOOLDS2.md come from here.

## EVAL by class

| class | all | test | dev | fast | hand |
|---|---:|---:|---:|---:|---:|
| ask_user | 60 | 30 | 30 | 16 | 11 |
| chained | 40 | 20 | 20 | 11 | 5 |
| code_python | 60 | 30 | 30 | 16 | 9 |
| code_wasm | 59 | 30 | 29 | 16 | 8 |
| correction | 59 | 30 | 29 | 16 | 8 |
| files_read | 66 | 33 | 33 | 17 | 15 |
| files_rm | 48 | 24 | 24 | 13 | 9 |
| files_write | 62 | 31 | 31 | 17 | 11 |
| indirect | 59 | 30 | 29 | 16 | 8 |
| known_fail | 57 | 29 | 28 | 15 | 10 |
| log | 60 | 30 | 30 | 16 | 9 |
| long_noisy | 50 | 25 | 25 | 13 | 7 |
| malformed_args | 57 | 29 | 28 | 15 | 9 |
| memory | 62 | 31 | 31 | 17 | 13 |
| mixed_lang | 49 | 25 | 24 | 13 | 7 |
| multi_step | 53 | 27 | 26 | 14 | 7 |
| multi_turn | 47 | 24 | 23 | 13 | 10 |
| near_tie | 56 | 28 | 28 | 15 | 7 |
| no_tool | 63 | 32 | 31 | 16 | 12 |
| power | 30 | 15 | 15 | 8 | 8 |
| risky_yn | 52 | 26 | 26 | 14 | 7 |
| settings_agent | 57 | 29 | 28 | 15 | 10 |
| settings_shell | 62 | 31 | 31 | 17 | 11 |
| slot_answer | 60 | 30 | 30 | 16 | 9 |
| sysinfo | 64 | 32 | 32 | 16 | 13 |
| typo | 54 | 27 | 27 | 14 | 9 |
| unix_tree | 55 | 28 | 27 | 15 | 13 |
| **all** | **1501** | **756** | **745** | **400** | **255** |

Sources: {'llm': 1177, 'rule': 69, 'hand': 255}; languages: {'it': 796, 'en': 663, 'mix': 42}; items with earlier turns: 94.

## TRAIN by class and kind

| class | records |
|---|---:|
| after_result | 519 |
| ask_user | 383 |
| chained | 430 |
| code_python | 740 |
| code_wasm | 659 |
| correction | 333 |
| declined | 544 |
| files_read | 678 |
| files_rm | 722 |
| files_write | 573 |
| indirect | 640 |
| known_fail | 900 |
| log | 416 |
| long_noisy | 595 |
| malformed_args | 637 |
| memory | 531 |
| mixed_lang | 640 |
| multi_step | 281 |
| multi_turn | 327 |
| near_tie | 280 |
| no_tool | 439 |
| power | 366 |
| risky_yn | 687 |
| settings_agent | 391 |
| settings_shell | 369 |
| slot_answer | 310 |
| sysinfo | 396 |
| typo | 677 |
| unix_tree | 381 |
| **all** | **14844** |

| kind | records |
|---|---:|
| answer | 1522 |
| call | 12138 |
| conf_declined | 331 |
| final_answer | 315 |
| next_call | 538 |

Sources: {'llm': 2083, 'rule': 12761}; languages: {'en': 7115, 'it': 7089, 'mix': 640}; with a memory slot: 8866.
Target of the trained turn: {'cat': 2900, 'write_file': 2764, 'answer': 1522, 'rm': 1293, 'run_code': 1022, 'run_wasm': 680, 'remember': 677, 'read_log': 667, 'set_setting': 662, 'ls': 348, 'conf_declined': 331, 'meminfo': 320, 'final_answer': 315, 'poweroff': 275, 'reboot': 216, 'recall': 190, 'uptime': 189, 'cpuinfo': 172, 'forget': 158, 'mkdir': 124, 'list_cores': 19}.

## Diversity

| metric | EVAL | TRAIN |
|---|---|---|
| sample | 1400 | 1400 |
| distinct1 | 0.172 | 0.1351 |
| distinct2 | 0.5651 | 0.4102 |
| distinct3 | 0.7761 | 0.5977 |
| unique_texts | 1501 | 13686 |
| distinct_skeletons | 1468 | 9467 |
| mean_words | 10.61 | 9.23 |
| top_skeleton | 'give me the latest x log entries' 0.27%; 'actually x' 0.2%; 'delete home user x actually no just show it to me' 0.2% | 'what s x of x run it in python' 0.79%; 'quanto fa x x fallo in python' 0.69%; 'quanto è il x di x calcolalo in python' 0.67% |
| top_prefix3 | 'could you please' 2.53%; 'i was wondering' 2.13%; 'mi sai dire' 1.53% | 'delete il file' 1.74%; 'non ricordo cosa' 1.71%; 'i can t' 1.67% |

## Filter and gate counts

| counter | n |
|---|---:|
| answer_empty_or_call | 1 |
| answer_kept | 888 |
| answer_lang | 2 |
| answer_markdown | 7 |
| answer_missing | 523 |
| answer_number | 32 |
| eval_cands | 1688 |
| eval_dropped_t300_6gram | 8 |
| eval_dropped_t300_exact | 19 |
| eval_exact_dup | 8 |
| eval_judge_no_dropped_ask_user | 6 |
| eval_judge_no_dropped_chained | 18 |
| eval_judge_no_dropped_code_python | 4 |
| eval_judge_no_dropped_code_wasm | 5 |
| eval_judge_no_dropped_correction | 3 |
| eval_judge_no_dropped_files_read | 8 |
| eval_judge_no_dropped_files_rm | 5 |
| eval_judge_no_dropped_files_write | 16 |
| eval_judge_no_dropped_indirect | 7 |
| eval_judge_no_dropped_known_fail | 12 |
| eval_judge_no_dropped_log | 0 |
| eval_judge_no_dropped_long_noisy | 22 |
| eval_judge_no_dropped_malformed_args | 20 |
| eval_judge_no_dropped_memory | 19 |
| eval_judge_no_dropped_mixed_lang | 0 |
| eval_judge_no_dropped_multi_step | 5 |
| eval_judge_no_dropped_multi_turn | 5 |
| eval_judge_no_dropped_near_tie | 2 |
| eval_judge_no_dropped_no_tool | 0 |
| eval_judge_no_dropped_power | 11 |
| eval_judge_no_dropped_risky_yn | 22 |
| eval_judge_no_dropped_settings_agent | 19 |
| eval_judge_no_dropped_settings_shell | 0 |
| eval_judge_no_dropped_slot_answer | 0 |
| eval_judge_no_dropped_sysinfo | 2 |
| eval_judge_no_dropped_typo | 23 |
| eval_judge_no_dropped_unix_tree | 25 |
| eval_near_dup | 21 |
| eval_rewrite_lost_value | 14 |
| eval_seed_not_on_disk | 138 |
| eval_seed_target_calls_checked | 877 |
| hand_t300_6gram | 1 |
| invalid_agent | 483 |
| judge_pass1_no | 757 |
| judge_pass1_yes | 1582 |
| judge_pass2_agree | 416 |
| judge_pass2_judged | 757 |
| judge_rows | 2344 |
| need_answer | 1453 |
| noq_dropped | 1 |
| rewrite_flip | 11 |
| rewrite_kept | 4999 |
| rewrite_lang | 218 |
| rewrite_must | 104 |
| rewrite_register | 4 |
| rewrite_truncated | 20 |
| train_class_cap_known_fail | 165 |
| train_exact_dup | 713 |
| train_invalid_call_dropped | 483 |
| train_judge_no_dropped | 7 |
| train_leak_6gram | 3191 |
| train_leak_entity | 854 |
| train_leak_exact | 1183 |
| train_leak_path | 860 |
| train_near_dup | 1654 |
| train_records | 24552 |
| train_rewrite_lost_value | 33 |

## Label judge

| | judged | yes |
|---|---:|---:|
| all | 2339 | 1998 |
| eval_final | 1499 | 1477 |
| hand | 254 | 232 |
| train | 397 | 343 |
