Decontamination dry run for mix v7 (data/agent_logs/decontam_v7.py; counts only). Cut options remove each matched window plus 64 tokens per side. 'panel windows' = the leak audit's sampled DEV-panel windows found in the source (before) and in what the option keeps (after).

| source | target | option | docs removed | tokens removed | share of tokens | panel windows before | after |
|---|---|---|---|---|---|---|---|
| hcompany_cu | loghub | drop_any | 158 | 6.8M | 3.52% | 27977 | 0 |
| hcompany_cu | loghub | cut_any | 158 touched | 2.7M | 1.37% | 27977 | 0 |
| posttrainbench | ra | drop_any | 2355 | 3737.2M | 100.00% | 1216999 | 0 |
| posttrainbench | ra | drop_rare | 2350 | 3737.2M | 100.00% | 1216999 | 0 |
| posttrainbench | ra | cut_any | 2355 touched | 331.1M | 8.86% | 1216999 | 0 |
| posttrainbench | ra | cut_rare | 2350 touched | 275.1M | 7.36% | 1216999 | 324001 |
| swe_chat | ra | drop_any | 12520 | 10148.1M | 97.81% | 694509 | 0 |
| swe_chat | ra | drop_rare | 11178 | 9608.3M | 92.61% | 694509 | 146 |
| swe_chat | ra | cut_any | 12520 touched | 567.4M | 5.47% | 694509 | 0 |
| swe_chat | ra | cut_rare | 11178 touched | 552.1M | 5.32% | 694509 | 46444 |
| naturebench | ra | drop_any | 1441 | 791.2M | 92.00% | 47725 | 0 |
| naturebench | ra | drop_rare | 1345 | 764.5M | 88.89% | 47725 | 193 |
| naturebench | ra | cut_any | 1441 touched | 51.9M | 6.04% | 47725 | 0 |
| naturebench | ra | cut_rare | 1345 touched | 46.5M | 5.41% | 47725 | 3352 |
