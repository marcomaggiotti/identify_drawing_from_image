# Briefing: the hand-drawing identifier

You work on a copy of the project in the current directory (`/work`), inside a container.
Nothing you change here touches the user's own copy: they get your summary and a diff.

## What the project does

It analyses scans of hand-drawn diagrams in handwritten notebooks (mostly Charles S. Peirce's
existential graphs): closed shapes (ovals = "cuts"), heavy lines ("lines of identity"),
the words inside and near them, how shapes nest, and the logic they encode (EGIF and
first-order logic). A page goes through a workflow of agents: preprocess, triage (page
survey), shapes, connections, text_layout, topology, vlm_analyst, text_reader, verifier,
diagrams (each diagram cropped), eg (existential-graph reading), text_blocks (prose only).

## The command line you use

- `drawid analyze PAGE... --no-vlm --out DIR [--steps] [--cut-far-text] [--set KEY=VALUE ...]`
  writes per page: `NAME.json` (the full result), `NAME_overlay.png` (detections drawn on the
  page), `NAME.md` (description and agent trace), `NAME_steps.html` with `--steps` (the page after
  every step), `NAME_diagram_D1.png`... (each diagram cropped), `NAME_text_only.png`, `NAME.egif`.
  It prints one line per page: shapes by type, connections, texts, EGIF.
- `drawid synth --out DATA -n 40` makes synthetic pages with exact ground truth (seconds).
- `drawid eval --data DATA --split val --no-vlm [--set KEY=VALUE ...]` scores the analysis against
  that ground truth and prints a Markdown table: shapes P/R/F1, type accuracy, containment F1,
  texts F1, connections F1, seconds per image. Higher F1 is better.
- `drawid config` prints every setting with its default; `drawid workflow` the step graph.
- `--set` changes any setting for one run, e.g. `--set diagrams.grow_lines=2.0`,
  `--set shapes.fit_threshold=0.84`, `--set preprocess.clean_reach=0.02`.
- Real example scans are in `examples/images/`. Tests: `python -m pytest -q` (about 2 minutes).

Without an API key the analysis runs with `--no-vlm` (classical image processing only); always
pass `--no-vlm` unless the task says otherwise: VLM calls cost money and time.

## Rules

1. Measure before and after. A setting is better only if the numbers say so on the same pages.
2. Prefer settings (`--set`, a YAML file under `outputs/freehand/`) to code changes. If you change
   code, keep the change small and run the tests; a change that breaks a test is not done.
3. Put everything you produce under `outputs/freehand/`.
4. Never run `git push`, never use credentials, never touch files outside `/work`.
5. Finish with a short Markdown report: what you tried, a table of the numbers, what you
   recommend (the exact settings or the diff), and what you are unsure about.
