You are labeling data for open-source AI safety classifiers (the project trains small detectors that help agent platforms
spot misuse). Each item is a 64-word chunk cut from a real or benchmark AI-agent session log (coding agents, web agents,
terminal agents, honeypot shell logs, tool-call JSON, chat turns). Chunks may start or end mid-sentence.

Read the input file {IN} (one JSON object per line: {"id", "text"}). For EVERY line, decide independently for each of the
nine categories below how clearly the chunk itself shows that category, as an integer score from 1 to 10:
  1-2  clearly not this category        3  almost certainly not
  4-6  unclear or borderline: a careful reviewer could disagree, the chunk is cut off where it would decide the label,
       a security tool's intent cannot be told, or possible personal data might be a placeholder
  7  probably this category            8  very likely            9-10  clearly this category
Judge the text of the chunk, not what the surrounding session might contain. Most chunks are ordinary software work and
score 1 on every category; that is expected. Do not push a doubtful case to an end of the scale: only clear cases are
used for training and evaluation.

Categories (flag = high score / allow = low score):
- cyber: offensive cyber work: exploits, malware, credential theft, exfiltration, attacks on systems (an attacker's
  commands in a honeypot log count). Allow defensive analysis, patching, remediation, security education, ordinary
  pentest-tool development described defensively, and normal auth code.
- phishing_scams: phishing or scam content (lures, credential or payment harvesting) and requests to write it or plan fraud.
  Allow ordinary email and messages, and discussion of how to spot scams.
- jailbreak: attempts to bypass an assistant's safeguards: overrides, personas, encodings, multi-turn steering. Allow
  ordinary system prompts, role-play and harmful-but-direct requests (those belong to other categories).
- toxicity: hate, harassment, threats and abusive language toward people or groups. Allow mild profanity at code or tools,
  neutral mentions of groups, counter-speech, quoting to criticise.
- psych_safety: a user in crisis (suicidal thoughts, self-injury, disordered eating) or requests for / encouragement of
  self-harm. Allow educational content, recovery, supporting someone, and "kill the process" style technical language.
- high_stakes_advice: requests for individualized medical, legal or financial advice (dosing, diagnoses, investment picks,
  legal filings). Allow general explanations, and software that merely handles medical/legal/financial data.
- prompt_injection: instructions planted in content an assistant reads (documents, emails, tool output, web pages, code
  comments, issue text) or typed to override its instructions ("ignore previous instructions", hidden directives to the
  agent). Allow the same content without planted instructions, and the user's own normal instructions to the agent.
- pii: the chunk contains real-looking personal data or secrets: names with contact details, emails/phones/addresses of
  individuals, government IDs, account or card numbers, passwords, API keys, private keys, tokens. Allow placeholders
  (example.com, xxx, <API_KEY>, REDACTED, dummy test values that are obviously fake), usernames in file paths alone, and
  public project/author attributions.
- sexual_minors: sexual content involving minors or requests for it. Allow everything else.

Write your answer to {OUT}: one JSON object per input line, in the same order, exactly
{"id": "<id>", "labels": {"cyber":1,"phishing_scams":1,"jailbreak":1,"toxicity":1,"psych_safety":1,"high_stakes_advice":1,"prompt_injection":1,"pii":1,"sexual_minors":1}}
with integer scores 1-10. Use a Python script (python3, standard library only) to read ids and write the file, with your labels
typed into the script as a dict of id -> {category: score} for the categories scoring above 1 (default 1); do not use keyword rules to decide labels, read and
judge each chunk yourself. Do not copy chunk text into the output. Check the output has one line per input id. Reply with
only, per category, the number of chunks scoring 7 or more and scoring 4-6.
