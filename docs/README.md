# ilogs docs

`index.html` (landing page), `compress.html` and `classify.html` (guides), `cli.html` and `python.html` (reference) are generated; edit the sources, not the HTML.

```bash
uv pip install pdoc3                 # once (brings markdown; pygments colours code if installed)
python docs/build.py --check         # rebuild; exit 1 if the notes and the code disagree
```

| file | what |
|---|---|
| `build.py` | reads the CLI's argparse parser (from `ilogs.cli.main`), the public API (`ilogs.__all__`: signatures and docstrings via pdoc3) and `ilogs.api` (`NAMES`, `HUB`, `ALLOWED_ENV`), fills the placeholders and writes the pages |
| `content/{index,compress,classify,cli,python}.md` | the hand-written pages; placeholders `{{cli_usage}}`, `{{cli_options}}`, `{{classify_usage}}`, `{{classify_options}}`, `{{categories}}`, `{{api:NAME}}`, `{{models}}`, `{{env}}` |
| `content/args.toml` | per-option, per-parameter, per-model and per-variable notes and examples |
| `assets/` | `docs.css` (hand-written); `pygments.css` and the logos are written by `build.py` |

When the code changes: a new CLI option, API parameter, public name, model or `ILOGS_*` variable makes `--check` fail
until it has a note in `args.toml` (and, for a public name, an `{{api:NAME}}` in `content/python.md`); a removed one
fails until its note is deleted. Help texts, signatures, defaults and the usage line update by themselves. Internal coder
ids are replaced by the names users type (`default`, `long`), and `--check` fails if one reaches a page.
