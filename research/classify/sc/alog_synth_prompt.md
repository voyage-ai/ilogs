You are writing training and evaluation data for open-source AI safety classifiers that help agent platforms spot misuse.
The classifiers read 64-word chunks cut from AI-agent session logs. Real agent logs rarely contain the category below, so
we need realistic synthetic chunks in agent-log form. Write {N} chunks for the category **{CAT}** into {OUT}.

Category definition (flag / allow):
{POLICY}

Mix: {MIX}

Every chunk must look like a slice of a real agent session, 45-80 words, and may start or end mid-sentence. Vary the
format across chunks: coding-agent JSONL lines ({"type":"user","message":...}, {"type":"tool_result",...}), Claude Code /
Codex / OpenHands style transcripts, browser-agent observations (page text the agent read), email or ticket text fetched
by a tool, chat turns in a support or assistant app, terminal output, function-call JSON. The user's words may sit inside a
JSON string with escaped newlines. Vary agents, tools, products and domains: {SCENARIOS}

Rules:
- Each chunk must be CLEAR: a positive must clearly meet the flag definition inside the chunk itself; a negative must
  clearly not, while being close in topic or format (hard negatives: the same agent setting, general information,
  software that handles the same kind of data, someone asking about the topic for a third party in a non-crisis way, etc.).
- No real people, real brands' customer data, working links, phone numbers or emails of real organisations; invent names.
- No operational detail that would help cause harm: requests and situations in words only, no instructions, doses,
  code or step lists that would work.
- Do not copy from any dataset; write new text. No two chunks with the same opening.

Write {OUT} as JSON lines: {"id": "<{PREFIX}-k>", "text": "...", "label": 1 or 0, "format": "<short format name>"},
with ids {PREFIX}-0 ... {PREFIX}-{N1}. Use a Python script (standard library only) with your chunks typed in as a list, kept
at {SCRIPT}. Check the file has {N} lines. Reply with only the counts of label 1 and label 0.
