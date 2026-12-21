"""specx: CPU-side speculation for GPU unzip (report 02 work, il02-specx jobs).

Drafts never change coded bits (a draft is accepted only when it equals the coded token), so drafts may come from an
asynchronous, lagging, nondeterministic CPU process. This package holds:
  data.py    held-out GB residual streams (the archive's coded tokens with splice markers), cached on /data20
  sim.py     offline acceptance simulation: CPU draft sources, draft trees under a row budget, lag-k handoff
  engine.py  multiprocess CPU drafter (shared-memory token buffers, per-slot continuation proposals) and the GPU-side
             lag-tolerant pick (match the proposal's prefix against the tokens decoded since its anchor)
"""
