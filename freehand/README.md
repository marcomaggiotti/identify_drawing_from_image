# FreeHand add-on

Lets a [FreeHand](https://github.com/microsoft/FreeHand) agent work **on** this project from the
outside: tune settings, review the example pages, try a fix, and report back with numbers.
It is kept apart from the project on purpose:

* nothing in `drawing_identifier/` imports or knows about this folder, and deleting the folder
  removes the add-on completely;
* the agent only uses the `drawid` command line, like a person would;
* it works on a **throw-away copy** of the project, inside a **Docker container**. Your own copy is
  never changed: you get a report and, if it changed code, a diff to apply or ignore.

FreeHand gives the model a single `bash` tool and, by design, has no sandbox and no approval
prompts. That is why it runs here only in a container that sees nothing but the project copy.

## What you need

* Docker (Docker Desktop on Windows or macOS). FreeHand does not run natively on Windows; in the
  container it does.
* An API key for a strong model: `ANTHROPIC_API_KEY` (Claude) or `OPENAI_API_KEY`. FreeHand's own
  results say small models do worse with it than with tools made for them, so local models are not
  a good fit here. Every run costs API money; see *Cost* below.

## Quick start

```bash
freehand/run.sh build                      # once: FreeHand + the project's dependencies, about 1 GB
export ANTHROPIC_API_KEY=sk-ant-...        # or OPENAI_API_KEY; or: freehand/run.sh login anthropic
export FREEHAND_PROVIDER=anthropic         # leave unset for OpenAI
freehand/run.sh tune-diagrams              # a prepared task ...
freehand/run.sh "why does examples/images/oval_with_sentence.png give no diagram?"   # ... or your own
```

On Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File freehand\run.ps1 build
$env:ANTHROPIC_API_KEY = "sk-ant-..."; $env:FREEHAND_PROVIDER = "anthropic"
powershell -ExecutionPolicy Bypass -File freehand\run.ps1 tune-diagrams
```

## Prepared tasks (`tasks/`)

| task | what the agent does |
|---|---|
| `review-pages` | analyses every page in `examples/images/`, lists what looks wrong per page, and tries cutting out the text far from the drawings where prose made false shapes |
| `tune-diagrams` | searches the `diagrams` settings against known answers on three example pages |
| `tune-shapes` | makes synthetic pages, scores the shape and line settings with `drawid eval`, and checks the best ones on the real pages |

A task is a short Markdown file: add your own to `tasks/`. Each prompt starts with `guide.md`,
the briefing that tells the agent what the project is, which commands to use, what the output
files contain and the rules (measure before and after, prefer settings to code, never push).
The briefing is sent in the prompt because FreeHand reads a project's `AGENTS.md` only in folders
you have marked as trusted, and never in headless runs.

## Results

Each run gets `freehand/runs/<time>-<task>/` (ignored by git):

| file | content |
|---|---|
| `summary.md` | the agent's final report |
| `activity.log` | every command it ran and what came back |
| `prompt.md` | exactly what it was asked |
| `work/outputs/freehand/` | what it produced: tables, scripts, analysed pages |
| `changes.diff` | its code changes, if any: `git apply freehand/runs/.../changes.diff` to keep them |

## Settings

| variable | meaning |
|---|---|
| `FREEHAND_PROVIDER` | `anthropic`, `openai-responses` (default), `openai-chat`, `copilot` |
| `FREEHAND_MODEL` | a model of that provider |
| `FREEHAND_ARGS` | other FreeHand flags, e.g. `--effort high` |
| `DOCKER` | `podman` instead of Docker |
| `FREEHAND_IMAGE` | another image name |

FreeHand's own settings and sign-in live in `freehand/.home/` (its `FREEHAND_HOME`), never in the
project and never in your home folder.

## Safety

* The container sees only the project copy and `freehand/.home/`: not your home folder, SSH keys,
  git credentials or the Docker socket. It runs as your user on Linux and macOS.
* It **can reach the network** (it has to, to call the model). Do not put secrets in the project.
* It cannot push: there are no git credentials in the container, and the copy has no remote.

## Cost

FreeHand has no command-line budget flag. It shows the cost so far after every turn in
`activity.log`, and its session settings `max_cost_usd` and `max_turns` stop a run (see
FreeHand's `docs/config.md`). The prepared tasks are written to stay small (for example "at most
12 combinations"); keep your own tasks just as bounded.

## Checking the add-on without Docker

`freehand/selftest.sh` runs `run.sh` with a fake container tool: it checks the prompt, the copy,
the saved report and the diff, and that your project is left untouched. No Docker, no API key.
