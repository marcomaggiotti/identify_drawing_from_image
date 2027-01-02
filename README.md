# identify_drawing_from_image

Agentic pipeline that looks at a picture and works out whether it contains a **hand drawing**. If it does, it identifies:

* **which shapes** are drawn: ellipse, circle, rectangle, rounded rectangle, triangle, diamond, polygon, an irregular closed region or a scribble
* **how the shapes relate**: nesting (which shape contains which, to any depth), overlaps and touching outlines
* **how they are connected**: lines, arrows and heavy "lines of identity", including what each line end is attached to and which outlines it crosses
* **what is written inside and near each shape**, and labels written on lines

The examples in [`examples/images`](examples/images) are scans of Charles S. Peirce's logic notebooks (existential graphs). They cover the hard cases: microfilm frames, two-page spreads, ruled and stained paper, pages rotated by 90°, nested ovals crossed by heavy lines, crossed-out words and scribbles.

Classical computer vision does the geometry, a **pluggable VLM** of your choice (Claude, GPT, Gemini, Ollama, vLLM/LM Studio, local HuggingFace models, or none at all) does the reading and judging, and **local models trained on synthetic images** fill the gaps.

![classical pass on an example page](docs/images/example_cv_overlay.jpg)

*Classical CV pass only, no VLM: nested ovals (S#), heavy lines and connectors (C#), and text regions (T#) to be read.*

## In short

1. **Clean the page**: crop it out of the scanner frame, fix the rotation, binarise the ink and optionally drop paragraphs of prose.
2. **Find the geometry** with classical CV (plus, as options, a YOLO detector trained on synthetic pages and an oval ensemble): the shapes, the lines and arrows between them, and where text is written.
3. **Work out the structure**: what is nested in what, which text is inside or near which shape, what each line end touches, and where each separate diagram is.
4. **Ask a VLM** for its reading of each diagram (its crop) and merge it with the geometry. Any provider can be used, including none.
5. **Read the text in the diagrams** with a local-first consensus: free local OCR first, then small and large local VLMs, then the cloud, moving up a tier only while engines disagree. The prose around the diagrams is read only when asked.
6. **Verify**: the VLM checks a numbered overlay of the detections and corrects it.
7. **Output** a JSON graph, an overlay image, DOT / Mermaid, a text description and a searchable index.

The system learns in two loops: synthetic pages with exact ground truth train the detector and VLM, and transcriptions you correct in the Benchmark tab fine-tune the OCR engines.

![workflow](docs/images/workflow.png)

![architecture](docs/images/architecture.png)

*The diagram sources are in [`docs/diagrams/`](docs/diagrams) as HTML. Edit them and re-render with any browser screenshot tool.*

**The whole workflow, step by step**, from polishing the scan to consensus and search: [`docs/PROJECT_AND_WORKFLOW.md`](docs/PROJECT_AND_WORKFLOW.md), and as a PDF with what each step does and uses: [`docs/workflow.pdf`](docs/workflow.pdf).

**Project proposal for the client** (scope, workflow, optional microservices, multi-agent framework, VLM consensus, delivery plan and the decisions to validate): [`docs/project_proposal.pdf`](docs/project_proposal.pdf), regenerated with `python docs/proposal/build.py docs/project_proposal.pdf`.

---

## Architecture

```mermaid
flowchart LR
    IMG[image] --> ORCH
    subgraph ORCH[Orchestrator]
      direction TB
      PLAN{{pipeline or<br/>VLM planner}}
      BB[(Blackboard<br/>AnalysisContext<br/>+ DiagramGraph)]
    end
    ORCH --> A1[preprocess] & A2[triage] & A3[shapes] & A4[connections] & A5[text_layout] & A6[topology] & A7[vlm_analyst] & A8[text_reader] & A9[verifier]
    A1 & A2 & A3 & A4 & A5 & A6 & A7 & A8 & A9 <--> BB
    REG[VLM registry<br/>profiles · specs · per-agent] -.-> A1 & A2 & A7 & A8 & A9 & PLAN
    LOCAL[local models<br/>YOLO-seg detector · LoRA VLM · TrOCR] -.-> A3 & A8
    SYN[synthetic generator] -.trains.-> LOCAL
```

Agents never call each other. They read and write a shared **blackboard** (the `AnalysisContext` with the `DiagramGraph` being built), and the **orchestrator** decides who runs next:

* `pipeline` mode (default) runs a fixed plan, then a **verification loop**. The verifier VLM sees the drawing next to a numbered overlay of the current detections ("set-of-marks"), corrects them, and can ask agents to re-run (for example, a relaxed shape re-scan or a re-read of the text).
* `planner` mode lets a VLM pick the next agent at every step, based on the blackboard state, the agents (as LangChain tools with their settings) and the history. Invalid or premature choices fall back to the default plan, so a weak planner can't break the run.

| agent | does | uses |
|---|---|---|
| `preprocess` | finds the page in a microfilm frame, fixes the orientation (classical guess, confirmed by the VLM), flattens stains and lighting, binarises the ink, removes ruled lines and gutters | CV + VLM |
| `triage` | finds the hand-drawn diagrams first, on the whole page: lines of identity, ovals with gaps and closed loops, each with the words on its line; then the page's mix of prose, diagrams, formulas and drawings (saved as `page` in the JSON) | CV + VLM |
| `separate` | splits the ink into two channels, diagrams first, then cuts the diagram channel into **one picture per diagram** (only its own ink, lines never cut); the next steps look at each picture on its own, and the text not related to the diagrams is set aside (on by default) | CV |
| `shapes` | finds closed outlines (enclosed areas, merged when lines cut them, plus filled outlines for cluttered interiors; pen gaps are bridged) and classifies them by IoU against fitted primitives. Can fuse a locally trained YOLO-seg detector | CV + local model |
| `connections` | erases outlines, separates connectors from handwriting by skeleton statistics, extracts heavy lines of identity by stroke width, detects arrow heads, and re-joins lines cut at outlines | CV |
| `text_layout` | groups the remaining ink into words and lines without crossing outlines | CV |
| `topology` | computes direct containment and depth, overlaps and touching shapes, inside/near placement of text, line-end attachment (text, outline, interior or free), crossed outlines and line labels | geometry |
| `vlm_analyst` | holistic VLM reading of the whole page, fused with the geometry: confirms or corrects types and adds missed shapes, texts and connections | VLM |
| `text_reader` | transcribes every text region from crops (batched, or a labelled sheet for single-image VLMs) with the agent's VLM, a local OCR (Tesseract, EasyOCR, TrOCR), or the **consensus cascade**: local and small engines first, bigger and cloud models only for the regions they disagree on | VLM / OCR |
| `verifier` | set-of-marks critique: remove, retype or add shapes, fix transcriptions, add or remove connections, request re-runs | VLM |

Without any VLM the classical agents still produce a full structural graph: shapes, nesting, connections and text locations. Only the transcriptions are missing.

## Run it on your PC

No setup knowledge needed: the launcher creates a private Python environment in `.venv`, installs everything, downloads the handwriting fonts and opens the web UI at http://127.0.0.1:7860.

1. Install **Python 3.10 or newer** (Windows: `winget install Python.Python.3.12`, or python.org with "Add python.exe to PATH" ticked; macOS: `brew install python`).
2. Download the code: `git clone https://github.com/marcomaggiotti/identify_drawing_from_image`, or GitHub's *Code → Download ZIP* and unzip it.
3. Start it:
   * **Windows:** double-click `start.bat`.
   * **macOS / Linux:** run `./start.sh` in a terminal.

   The first run installs about 1–2 GB of packages (mostly PyTorch for EasyOCR) and takes a few minutes. Later runs start in seconds.

   To stop the app press **Ctrl+C** in its terminal (or close the window). It ends at once, even in the middle of an analysis with a model on the GPU: nothing is left to save at that point. On Windows, cmd may then ask *Terminate batch job (Y/N)?*: answer Y. The window stays open only when the app failed, so its error can be read.

| Command | What it does |
|---|---|
| `start.bat` / `./start.sh` | UI, local OCR (Tesseract, EasyOCR, TrOCR) and the Claude / GPT / Gemini clients |
| `start.bat full` | also local HuggingFace VLMs and the YOLO detector (large download; a GPU helps) |
| `start.bat update` | reinstall after downloading newer code |

Everything works offline with the classical pipeline. Optional extras:
* **Tesseract** (the fastest local OCR tier): `winget install UB-Mannheim.TesseractOCR`, `brew install tesseract` or `sudo apt install tesseract-ocr`. The app finds it in its default Windows folder; set `TESSERACT_CMD` if it is installed somewhere else.
* **A free local VLM**: install [Ollama](https://ollama.com/download), then run `ollama pull qwen2.5vl:3b` (or `qwen2.5vl:7b` with 16 GB RAM or more). The profiles `ollama-qwen-small` and `ollama-qwen` then appear as available, and the consensus uses them before any cloud model.
* **Cloud models**: create a file named `.env` next to the launcher with lines such as `ANTHROPIC_API_KEY=sk-ant-...`, `OPENAI_API_KEY=...` or `GEMINI_API_KEY=...`. It is git-ignored, and the launcher loads it.

The command line works from the same environment: `.venv\Scripts\drawid analyze page.jpg` on Windows, `.venv/bin/drawid analyze page.jpg` on macOS / Linux.

## Install

```bash
pip install -e .                    # core: numpy, opencv, scikit-image, scipy, pydantic, pyyaml
pip install -e '.[anthropic]'       # + Claude      (or [openai], [gemini])
pip install -e '.[hf]'              # + local HuggingFace VLMs / LoRA fine-tuning
pip install -e '.[yolo]'            # + the local detector (ultralytics)
pip install -e '.[ui]'              # + web UI (gradio)
pip install -e '.[ocr]'             # + local OCR engines (pytesseract + easyocr; also: apt install tesseract-ocr)
pip install -e '.[all,dev]'
drawid fonts                        # free handwriting fonts for the synthetic generator (Google Fonts, OFL)
```

## Quick start

```bash
drawid analyze examples/images/robber_policeman_graph.jpg --vlm claude --print
drawid analyze examples/images/ --no-vlm --out outputs/        # classical CV only
drawid ui                                                      # web UI with VLM drop-downs
```

Each image produces the following in `--out`:

| file | content |
|---|---|
| `NAME.json` | the full `DiagramGraph`: shapes, connections, texts, relations, agent trace |
| `NAME_overlay.png` | detections drawn over the page |
| `NAME.md` | plain-English structure, agent trace, Mermaid diagram |
| `NAME.dot` / `NAME.mmd` | Graphviz (nested clusters) and Mermaid exports |
| `NAME_working.png` | the cropped/rotated page that all coordinates refer to |

Python:

```python
from drawing_identifier import analyze, Orchestrator, load_config

res = analyze("page.jpg", vlm="ollama:qwen2.5vl:7b")
for s in res.graph.shapes:
    print(s.id, s.type.value, "inside", s.parent_id, "texts:", [res.graph.text(t).text for t in s.text_inside])
for c in res.graph.connections:
    print(c.id, "heavy" if c.heavy else c.type.value, "joins", c.attached_ids(), "crossing", c.crosses)
```

## Choosing the VLM

**The VLMs that read each diagram.** In the Analyse tab, under *VLM for all agents*, **VLMs that read each diagram** chooses the models that read the diagrams one at a time: the VLM analyst on each crop, and the diagram check. They are used in the order you pick them: the first one's reading is merged into the detections, the others are second opinions compared with it. Each profile says whether it could be used when the UI started; one that cannot (its server is not running, a key is missing) is left out with a warning in the console. Pick nothing and the diagrams are read as *VLM for all agents* says (`auto` = every available model). In a config file: `diagram_vlms: [hf-qwen, ollama-qwen-small]`.

**Local models on an NVIDIA GPU.** Only one local Hugging Face model (`hf-qwen`, `hf-smolvlm`, a fine-tuned one) is kept in the GPU's memory at a time: a re-run or a diagram re-processed alone reuses the model already loaded (never a second copy), loading another model unloads the others, and each step asks one model about everything before the next. Two models side by side need about 12 GB, and when they do not fit, accelerate moves part of one to the CPU ("Some parameters are on the meta device because they were offloaded to the cpu"), which makes every answer slow. When a model loads, the console says which GPU it is on, how much of its memory is in use, and whether any part had to go to the CPU. Set `keep_loaded: true` in a profile's `extra` to keep that model loaded beside the others, if your GPU has room. **■ Stop** ends a local model's answer within one token, and an answer that runs past the profile's `timeout` (180 s on a GPU, at least 900 s on the CPU) is cut off with a message: on Windows a full GPU spills into the computer's memory without an error, and answers then take many minutes.

```bash
drawid vlms        # profiles, providers, and which ones are usable right now (keys / servers found)
drawid agents --vlm claude --agent-vlm text_reader=ollama-qwen   # who would use what
```

* **Profiles.** `claude`, `claude-sonnet`, `claude-haiku`, `gpt`, `gemini`, `ollama-qwen-small`, `ollama-qwen`, `ollama-llama`, `vllm-qwen`, `hf-qwen`, `local-finetuned` and `mock`. Add your own in a YAML file (see [`configs/example.yaml`](configs/example.yaml)).
* **Ad-hoc specs.** `provider:model[@base_url]`, for example `anthropic:claude-opus-5-5`, `openai:gpt-5`, `gemini:gemini-2.5-pro`, `ollama:qwen2.5vl:7b@http://gpu-box:11434`, `vllm:Qwen/Qwen2.5-VL-7B-Instruct`, `lmstudio:<model>`, `openrouter:<model>` or `hf:Qwen/Qwen2.5-VL-3B-Instruct`.
* **`auto`** (the default) picks the first usable entry in `auto_preference` (Claude, GPT, Gemini, Ollama `qwen2.5vl:7b`, Ollama `qwen2.5vl:3b`, vLLM, `hf-qwen` (Qwen2.5-VL-3B), SmolVLM). With `auto`, the other usable entries also read the whole picture as second opinions (`vlm_analyst.compare: all | local | none`). **`none`** runs classical CV only.

  In-process Hugging Face models (SmolVLM, `hf-qwen`) count for `auto` only when the PC has a GPU and the weights are already downloaded: on a CPU they take minutes per answer, and a first use downloads several GB. Select them explicitly to use them anyway, or set `extra: {auto_on_cpu: true}` in the profile. On a CPU, Ollama with `qwen2.5vl:3b` is much faster. SmolVLM 2B is also too small to follow the JSON format reliably.

  **NVIDIA GPU on Windows:** the PyTorch that pip installs on Windows is CPU-only. `start.bat` detects an NVIDIA GPU (`nvidia-smi`) and replaces it with the CUDA build once; at every start it prints `PyTorch device: <your GPU>` or `CPU only`. Ollama uses the GPU by itself, with no extra step.

  The orientation check asks the VLM only for pages the classical estimate turned by 90° (`preprocess.orientation_use_vlm: vertical`); use `always` for every page or `never` to skip it.
* **Per agent.** Use `--agent-vlm verifier=claude --agent-vlm text_reader=ollama-qwen`, or `agent_vlms:` in the config. For example, a cheap local model can read hundreds of crops while a strong model verifies and plans. `planner` is a valid agent name too.
* **Web UI.** `drawid ui` has a global VLM drop-down (or a custom spec) and per-agent drop-downs.
* Each profile also sets `max_image_side`, `max_images_per_call`, `bbox_format` (`xyxy_1000`, `yxyx_1000` or `xyxy_pixels`), `temperature`, `max_tokens` and `extra` (request parameters, `adapter_path` for LoRA weights, `device_map`, `dtype` …).
* **Qwen2.5-VL answers in pixels.** Whatever the prompt asks, Qwen2.5-VL gives boxes in pixels of the image its processor made: sides rounded to multiples of 28, at most 1280 × 28 × 28 pixels. (Qwen2-VL used a 0–1000 grid.) Every Qwen2.5-VL profile, including one typed as a custom spec such as `ollama:qwen2.5vl:7b`, therefore uses `bbox_format: xyxy_pixels`. It sends an image already of that size (`pixel_multiple: 28`, `max_pixels: 1003520`), so the processor does not resize it again and each pixel in the answer maps back exactly. Small diagram crops are enlarged to at least 640 px (`min_image_side`) so the handwriting is legible. A profile that sets these fields keeps its own values. A fine-tuned adapter (`adapter_path`) keeps the 0–1000 grid it was trained on. Before this, the model's shapes on a small crop landed far too small, near the crop's top-left corner.
* For the consensus cascade, profiles can also set `local`, `params_b` (model size), `cost_rank` (0 free … 5 most expensive) and `weight` (vote weight). These are inferred when not set: `hf`, `ollama` and `localhost` servers are local, the size comes from the model name (`qwen2.5vl:7b` → 7B), and the price from the model family (haiku / flash < sonnet / gpt-5 / pro < opus).

## Transcription benchmark and consensus

### Benchmark tab

`drawid ui` → **Benchmark** tab: select a segment and compare every way of reading it, in one view.

![benchmark tab](docs/images/benchmark_tab.jpg)

1. **Pick a page.** Upload one, choose an example, or load a synthetic sample whose true text is known (it fills in the reference).
2. **Select the segment.** Click two corners on the page, pick one of the text regions found by **Detect text regions** (rotated pages are turned upright), or type coordinates. You can also rotate the segment and set the padding.
3. **Choose the engines.** Every configured VLM profile, extra VLM specs you type in, Tesseract in 4 page modes, EasyOCR and 4 TrOCR checkpoints. Each engine can run on 3 image variants: original, contrast-enhanced and binarised. Engines that can't run here are listed with how to enable them (API key, `ollama pull`, `pip install` …).
4. **Optionally type the reference** (the ground truth).
5. **Compare all selected engines** runs every engine × variant in parallel. One table shows each reading with a character diff against the reference, or against the consensus when there is no reference. It also shows CER, agreement with the other engines, confidence and time. Rows that support the consensus are green. Change the reference and press **Re-score**: nothing is re-run. Results download as JSON and CSV.
6. **Consensus cascade** shows the escalation plan, which engines were called, what each one read, and which ones weren't needed.

The same from the command line:

```bash
drawid engines                                         # every engine, in consensus order, with availability
drawid transcribe page.jpg --box 105,478,528,543 --variants original,binarized --reference "Some A is r every B"
drawid transcribe page.jpg --box 105,478,528,543 --consensus --engines auto          # local first, cloud only if needed
drawid transcribe page.jpg --box ... --consensus --no-remote --json result.json      # never leave the machine
```

### Consensus between engines: local first, small to expensive

Engines are ordered **local before remote**, then by size and price, and grouped in tiers:

| tier | engines (default config) | default vote weight |
|---|---|---|
| 0 local OCR | Tesseract (4 page modes), EasyOCR, TrOCR (small / base / large) | 0.6 |
| 1 local VLM ≤ 4B | `ollama-qwen-small` (qwen2.5vl:3b), `hf-qwen` (Qwen2.5-VL-3B), `hf-smolvlm` (SmolVLM 2B), `local-finetuned` | 1.0 |
| 2 local VLM > 4B | `ollama-qwen` (7B), `vllm-qwen` (7B on localhost), `ollama-llama` (11B) | 1.3 |
| 3 cloud, cheap | `claude-haiku`, `gemini` (flash) | 1.5 |
| 4 cloud, mid | `claude-sonnet`, `gpt` | 2.0 |
| 5 cloud, top | `claude` (opus) | 2.5 |

The cascade runs the cheapest tier, votes, and **escalates only if the answers so far don't agree**:

* **Similar readings form one cluster.** Two readings belong together when their normalised edit-distance similarity is at least `similarity` (0.85 by default).
* **A cluster wins when it has enough independent support.** It needs at least `min_agree` independent engine families (2 by default) and at least `agreement` of the weighted vote (60% by default). Weights grow with the tier and are scaled by each engine's confidence.
* **An engine can't vote with itself.** Several modes of one engine (Tesseract's page modes, the TrOCR checkpoints) collapse into a single vote.
* **The final text depends on how many engines agree.** With three or more, it is a word-level weighted vote (ROVER-style), so they correct each other's slips. Otherwise it is the reading of the strongest supporting engine.
* **Only disputed segments go up.** On a page with many text regions, only the regions still in dispute are sent to the next tier, so the expensive models only see the hard cases.
* **Cloud calls can be ruled out.** `allow_remote: false` never leaves the machine. `max_tier` caps the escalation, and `per_engine` escalates one engine at a time instead of a whole tier.
* **No consensus is labelled honestly.** When nothing agrees, the answer is returned as `best_effort` with its agreement share, instead of being presented as certain.

Use it in the pipeline with `--ocr consensus`, or set `text.ocr: consensus`. Each text item then records `attributes.consensus` (status, agreement, supporting engines, tiers run), and the trace says how many regions were settled locally and how many remote calls were made. The settings live in the `consensus:` section of the config.

API keys are read from environment variables (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, or the profile's `api_key_env`). Never put keys in config files.

## Peirce's existential graphs

The last agent, `eg`, reads the finished diagram as one of Peirce's existential graphs and writes it out as logic:

| Detected | Existential-graph meaning |
|---|---|
| page outside every closed curve | sheet of assertion |
| closed curve (oval, box...) | cut: negation of what it encloses |
| word in an area | spot (predicate); the points where lines touch it are its hooks, read left to right |
| heavy line, including branches that join | line of identity (ligature): one individual |
| outermost area a line reaches | where that individual is quantified |

For a scroll drawn as "man" in an outer cut and "mortal" in an inner cut, with one heavy line between them, the output is:

```
EGIF: ~[ [*x] (man x) ~[ (mortal x) ] ]
FOL:  ∀x (man(x) → mortal(x))
```

The result is stored in `graph.eg` (areas, spots, lines, issues), written to `<page>.egif`, and shown in the description and the UI. The rules of the notation also act as a checker. Overlapping cuts, empty cuts, unread spots and loose line ends are reported as issues, because they usually mean a detection error rather than a strange graph.

* `drawid analyze page.jpg` prints the EGIF and the first-order formula.
* `drawid eg out/page.json --write` re-reads a saved analysis, for example after correcting texts by hand.
* Settings are in the `eg:` section of the config: which strokes count as lines of identity (`line_mode`), how far apart two line ends can be and still join, and which text on the sheet counts as a spot. Free sentences beside the figure are treated as prose.

## LangChain / LangGraph: where and why

LangChain is used where it saves code, not as a framework around everything. `langchain-core` is installed with the project; LangGraph and the `langchain` VLM provider come with `pip install 'drawing-identifier[langchain]'` (included by the launchers).

- **Every agent is a LangChain tool** (`agents/lc_tools.py`, `AgentToolkit`). Each agent becomes a `StructuredTool` with its name, its description and a typed settings schema, for example `shapes(mode: replace|merge, relax: bool, min_shape_scale, fit_threshold, gap_close_scale)`, `text_reader(force, ids)`, `eg(force)`; plus a `finish` tool. Calling a tool:
  - refuses when the step cannot run yet, with what to run first (*shapes needs preprocessed first: run preprocess*), or when it needs a VLM and has none;
  - checks the settings with the schema: unknown settings are dropped, and an invalid value (`mode: "bogus"`) does not reach the image code (the step runs with its defaults);
  - runs the agent on the shared blackboard and returns a LangChain `ToolMessage`: the agent's summary as the text a model reads, its `AgentReport` as the artifact.

  The **planner** mode and the Analyse tab's **Step by step** buttons both call these tools. Because they are standard LangChain tools, the same list can be given to any chat model that calls tools natively (`model.bind_tools(toolkit.tools)`), shown in LangSmith, or used in a LangGraph `ToolNode`.
- **The planner is a LangChain chain** (`agents/planner.py`): a `PromptTemplate` filled with the tools and their state (`[ready]`, `[done]`, `[waiting]`, `[unavailable]`), the analysis so far and the recent history, sent with a small picture of the page to the planner VLM; its JSON answer is read into a `PlannerChoice` (tool, settings, reason) and the tool is called. The choice is asked as JSON rather than through native tool calling because the local VLMs (Qwen, SmolVLM) answer JSON reliably but do not all support tool calling. A choice that cannot be taken (unknown, not ready, a step that already failed, the same step a third time in a row, `finish` before the nesting is known) is replaced by the fixed pipeline's next step.

- **Running the workflow: `orchestrator.mode: langgraph`** (Analyse tab: *langgraph*). The workflow is already a graph, so LangGraph runs the graph drawn in the Workflow tab directly. The verifier's "check, repair, check again" loop becomes a conditional edge with a cycle (`drawid workflow --langgraph` prints the compiled graph as Mermaid). LangGraph also adds step streaming, checkpointing and LangSmith tracing (`LANGSMITH_TRACING=true`). Steps still run one at a time, because every agent writes to the same shared graph. The results are identical to `pipeline` mode, which stays the default and needs no extra package.
- **More VLM providers: `provider: langchain`**. LangChain's `init_chat_model` reaches dozens of providers (AWS Bedrock, Azure, Vertex, Mistral, Groq, Together, ...) through one adapter. For example, `--vlm langchain:mistralai:pixtral-large-latest` (install the provider's LangChain package, here `langchain-mistralai`).
- **Not used for** the agents' own work (computer vision plus our own VLM calls on images), the consensus cascade, or the main VLM providers. Those keep their own code: direct control over image limits, JSON mode and token accounting. A tool only decides *whether* its agent may run now and *with which settings*.

## Text-only parts of the page

The `text_blocks` agent finds the parts of the page that are only text: prose and formulas with no drawing in them. It removes the drawing ink (figures with the words written in them and heavy lines, via the page cleaner), then long strokes that are not writing (rules, brackets, curves, page borders). The remaining ink is grouped into blocks by line and word spacing. The Analyse tab's **Text only** view shows that ink cut out onto blank paper, with each block's id and reading. The blocks are saved as `text_blocks` in the JSON, and the image as `<name>_text_only.png`.

Known limits: a prose line that touches a diagram stays with the diagram, and a fragment of a broken oval can come through as text.

### Diagrams first: triage, then two channels

The first two steps after preprocessing find the diagrams and set the rest of the page aside, so the shape, line and text-layout steps never see the prose.

1. **Triage** (`vision/diagram_first.py`) looks for three kinds of evidence on the whole page. Each is grown along its line to take in the words written right next to it:
   * **lines of identity**: thick, straight, solid strokes with blank paper above and below, standing on a line of their own (`man ▬  ▬wounded`, with no outline at all). A dash, an underline or a strike-through in a sentence does not count: it has letters right next to it;
   * **ovals with gaps**: the ink's skeleton is cut into arcs; arcs that lie on one convex outline and trace both its long sides and at least one end make an oval, even when it is open at one end or drawn as separate arcs;
   * **closed loops**, as before.

   **A line always ends at a word.** A line of identity drawn out of an oval (`man ▬(disgraced)`) belongs to the oval's diagram with the word at its free end: the search for that word starts where the line stops, not at the oval's edge, so a long line does not leave its word outside. Later, a line end that touches nothing takes the word written straight ahead of it, up to two text heights away (`WORD_AHEAD_LINES` in `vision/topology.py`).

   The regions are shown in the Steps notebook with why each counts, and saved as `page.diagram_regions` and `page.diagram_reasons`.
2. **Separate** keeps the ink in those regions (plus a margin, `separate.margin_lines`) as the **diagram channel**. A line leaving a diagram is kept whole when most of it lies inside, and a piece of ink that is a figure by itself (a closed or open outline) is always kept, framed or not. Everything else is the **text channel**. When triage finds no diagram, nothing is cut.
   From then on the **working image itself is the diagrams only** on white paper: the shapes, lines, VLMs, text reader, diagram crops, the Detections view and every picture in the Steps notebook see the diagrams and nothing else. The whole page is kept (`prep.page_image`) for the text steps and the page views.
   Then **separate cuts the diagram channel into one picture per diagram** (`separate.one_image_per_diagram`, on by default), numbered D1, D2… top to bottom. The diagrams are found as the `diagrams` step would find them (the triage regions and the loops in the ink as seeds, each taking in its whole drawing, two drawings with empty paper right across between them kept apart), and every piece of ink belongs to the one diagram whose box holds most of it. So each picture holds only its own diagram's ink on white paper, even when two diagrams' boxes overlap, and a line leaving the diagram is never cut. The notebook's `separate` cell shows the pictures as cards, and the **Diagrams** tab shows them as soon as this step is done.

   **The next steps look at each picture on its own**: the shapes, the lines and the words are found in each diagram's picture (the code is in `agents/parts.py`: `DiagramPart.prep` gives a step the picture as if it were the page, `placed` puts what it found back on the page), and every element is tagged with its diagram (`attributes.diagram`). Topology relates only the elements of the same diagram, so an oval of one diagram never holds a word of another. The VLMs read and check each picture, the text reader cuts each word out of its diagram's picture, and the database stores these pictures as the diagrams' crops. With the setting off, the steps see the whole diagram channel at once, as before.
3. The **shapes** step adds the ovals triage found that the shape detector missed (drawn open, broken, or as two arcs), as ellipses marked `source: triage`, so they count as cuts of the existential graph.
4. The **diagrams** step lists the diagrams cut out by `separate`, each with the shapes, texts and lines found in its picture (with the picture setting off, it uses the triage regions as seeds on the diagram channel).
5. The **text channel** is still there: `text_layout` adds its lines as text items marked `channel: text` (read with "Read the text outside the diagrams too"), the **Text only** view and `text_blocks` show it, and the logic reader never makes them part of a graph.

The Analyse tab's **Remove the text not related to the diagrams** checkbox turns this on or off (on by default; `drawid analyze --keep-all-ink`, or `separate.enabled: false`, turns it off). The slider sets the margin round each diagram. The **Drawings only** view (`<name>_drawings_only.png`) shows the diagrams only, on white paper; the triage cell of the Steps notebook shows it right after the diagrams are recognised. The older cut by distance from the shapes (`preprocess.clean_prose`) is still there for old configs.

Every threshold is in `DiagramFirstParams` and can be changed per run with `triage.diagram_first` in the config, or in the Workflow tab's tool panel for the `triage` step.

Known limits: on low-resolution pages a heavily written word or a loop of letters can still pass as a line of identity or an oval (on the logic example: the title "Logic" and one prose line). A long thin stroke crossing the page is cut at the diagram's edge, not followed.

## Letting a coding agent work on the project (optional add-on)

The [`freehand/`](freehand/) folder runs a [FreeHand](https://github.com/microsoft/FreeHand) agent on a throw-away copy of the project, in a Docker container, to tune settings or review pages through the `drawid` command line and report back with numbers. It is separate from the project: nothing here imports it, and deleting the folder removes it. See [`freehand/README.md`](freehand/README.md).

## Each diagram, cropped

The `separate` step cuts each diagram on the page out as its own picture, and the `diagrams` step lists them; the Analyse tab's **Diagrams** tab shows those pictures as a grid of previews (tick or untick **Crop each diagram**), and each is saved as `<name>_diagram_D1.png`, `_D2`, ... The list is in the JSON as `diagrams`, with the shapes, texts and lines inside each. The rules below decide where each diagram's box goes.

A diagram starts from a closed outline (an oval, a box, a cut) clearly bigger than a line of text, or an outline left open (cut by the page edge), then takes in the labels and lines round it. Outlines are found directly in the ink, also in fainter pencil, so a thin or low-resolution oval the shape detector misses still counts; shapes the detector did find are used too. Sizes are measured in text-line heights, so the settings (`diagrams:` in the config) work at any resolution.

**A crop never cuts the drawing** (`diagrams.whole_drawing`, on by default). Each diagram takes in:
- everything drawn connected to its outline: a line of identity leaving the cut and the word written at its end, a second box joined by a heavy line;
- every outline drawn round it, so a nested figure comes with all its outer cuts and frames. A dashed or broken frame counts when its strokes run along at least three sides (within `frame_lines` of the figure) and is followed past the corners; a single stroke running the whole height of one side counts too;
- every line the line step found that starts inside it, or a heavy line that crosses it.

Prose next to a diagram is not taken in: its words are short and never run along a vertical side. The page's straight rules (a margin rule, the scan's border, strokes longer than 60% of the page) do not join a figure to the rest of the page, though a figure drawn across the margin rule stays whole. Diagrams whose crops then overlap by half become one.

**Two figures are never cropped as one.** A shape from the shape step starts a diagram only when ink really runs along its outline, so a phantom rectangle pieced together from the sides of two figures side by side (and a dotted rule above them) cannot join them. As a last step, a diagram is split wherever empty paper at least one line height wide (`diagrams.split_lines`) runs right across it, ignoring dots and lines running through the whole crop; each side must hold a figure of its own, so a label stays with its figure. A line of identity drawn from one figure to the other leaves no such gap, so a graph drawn as two joined parts stays one diagram.

Example: on `examples/images/two_diagrams_rotated.png`, a low-resolution page turned 90°, the two "man / wounded" ovals come out as D1 and D2, upright, with their labels and without the prose around them. On `examples/images/rotated_nested_rectangles.jpg` the four figures come out whole, the big one with all four of its frames, two of them drawn as broken strokes. Known limits: an oval whose outline is broken in the scan is missed (`oval_with_sentence.png`); ruled boxes or heavily overwritten prose can come out as small extra diagrams; and a line too faint to survive binarisation, which the line step also misses, cannot hold two parts of a figure together (the "rejects" oval next to D4 on `logic_universal_color.webp`).

**Click a segment to see its values.** Click a preview and the diagram's own picture is shown below it, enlarged (up to 4× on a low-resolution page, so small writing is legible), with only its own segments drawn on it: the shapes, lines and texts found in it. The same segments are listed beside the picture. Click one in the picture, or pick it from the list, and it is pointed out in magenta on the picture (the rest faded) and its values appear beside it. The page stays on the Diagrams tab:
- **what identifies it**: its id and kind, the **colour** it is drawn in (with its hex code), its **position** (its box in the diagram's picture and on the page), its **centroid** (the centre of mass of a shape's outline, of a line's path weighted by length, or of a text's box), its **number of points** (on a shape's outline, along a line's path, or a text box's 4 corners) and a shape's area or a line's length;
- a shape: how sure the detector is and which one found it, what it is inside and how deep, what it contains, the text inside and near it, and the lines touching or crossing it;
- a line: what each end touches (and whether it has an arrow head), what it crosses, its labels;
- a text: its reading, or why it was not read, each engine's reading and the consensus, and where it is written (inside a shape, on a line, near one, or free).

When a click falls on several detections, the smallest one under it wins: a word before the oval it is written in, the oval's outline before the region it encloses. Detections lying exactly on top of each other can be reached through the list. A click on empty paper picks nothing again.

## Every VLM checks each diagram

The last step of the analysis, `diagram_check`, asks every VLM in use to check each diagram, then compares all the readings of that diagram. For each diagram, largest first (at most `diagram_check.max_diagrams`, 12):

1. The VLM is shown one picture with two halves: the diagram as drawn, and the same diagram with what the pipeline found drawn and labelled (S1, C2, T3…). It is also told the pipeline's reading in words: the shapes and what they hold, the lines and their ends, the words read, and the EGIF.
2. It first describes everything it can see in that one diagram: the kind of diagram and a list of observations (every shape, every line and where its ends go, every word and where it sits, crossings-out), one short sentence each. Then it gives a verdict on that reading (correct, partly, wrong), the number of cuts it sees, the words it reads, what is missing or wrong, words misread, its own EGIF of the diagram and one sentence on its meaning.
3. The readings are compared, using the same vote as the database (`consensus:` settings):
   - `pipeline`: the agents' detections, read as an existential graph;
   - `vlm:<model>`: what each VLM drew when it read the diagram's crop (`vlm_analyst`);
   - `vlm-check:<model>`: the EGIF each checking VLM wrote.

   One model counts once, however many answers it gave, and its EGIF outweighs the bare outline of what it drew. A reading that saw nothing in the diagram does not vote.

With `default_vlm: auto` every available VLM checks (`diagram_check.compare: all`); `local` skips the paid cloud models and `none` asks one model only. Each diagram costs one call per VLM, so on a slow local model lower `max_diagrams` or switch the step off in the Workflow or Agents tab. Without any VLM the step is skipped.

**Where to see it:**
- **Diagrams tab:** under the picked diagram, "VLM check of D1": the agreed reading, then "What <model> sees" as bullet points for each VLM, the differences, and (folded) a table with one row per reading (EGIF, cuts, words, verdict, and whether it backs the agreed reading), where the VLMs disagree with the pipeline, and what each VLM says the diagram means. The previews' captions say whether the readings agree.
- **Steps notebook:** the `diagrams`, `vlm_analyst` and `diagram_check` cells show a gallery: one card per diagram, its own cut-out picture with bullet points under it. `diagrams` lists what the agents found (each shape and what it holds, each line and its ends, the words outside, EGIF and logic); `vlm_analyst` lists what each VLM drew when it read that crop; `diagram_check` lists, per VLM, the kind, every observation, cuts, words, EGIF, meaning and verdict, then all readings compared.
- **JSON:** `diagrams[i].check`. **Database:** each check is saved as a `vlm-check:<model>` interpretation of the diagram, so the diagram's consensus there includes it.

The check does not change the detections: it reports. To act on it, correct the diagram in the Database tab (a person's reading always wins) or mark it as a test case.

## Reading the diagrams first

By default only the text in the diagrams is read (`text.scope: diagrams`). Reading handwriting is the slow part of an analysis, and most of the writing on a manuscript page is prose. So the diagrams are found right after the shapes and lines, before anything reads handwriting, and then:
- the text reader transcribes only the texts lying in a diagram's box. The others are left unread, marked `"unread": "outside the diagrams ..."` in the JSON;
- the VLM is shown each diagram's crop on its own, not the whole page: at most `vlm_analyst.max_diagrams` (12), the largest first. Its answers are put back in place on the page. It sees each diagram larger, and it cannot place lines of prose inside a figure. A crop whose answer cannot be used does not lose the others.

To read the prose as well, tick **Read the text outside the diagrams too** in the Analyse tab, or run `drawid analyze page.jpg --read-all-text` (`text.scope: page`). A single zone can also be read on its own in the Database tab. When the diagrams step is switched off (untick **Crop each diagram**), the whole page is read as before. When no diagram is found on a page, nothing is read.

On the example pages, the default reads 9 of the 68 text regions on `two_diagrams_rotated.png`, 15 of 72 on `robber_policeman_graph.jpg` and 34 of 92 on `logic_universal_color.webp`. The broken oval on `oval_with_sentence.png` is not found, so nothing is read there unless asked.

## The page after every step

The **Steps** tab in the Analyse tab shows the analysis like a notebook: one cell per workflow step (`In [n]: agent`), with the step's time, what it found and a picture of the page after it. The notebook fills in while the analysis runs: Analyse brings the **Steps (notebook)** tab to the front, each step's cell appears as soon as the step is done, and an `In [*]` cell (also summed up in a line at the top) shows the step running now and what it is on, e.g. `vlm_analyst · D2 (2/5)`. The **Diagrams** tab is filled as soon as the `diagrams` step is done, while the rest still runs: the gallery, the list and the first diagram with its segments can be used at once, and they are updated when a later step changes the diagrams (words read, the VLM check). The other result tabs are filled at the end.

**Larger view:** the button over the result tabs, **⇔ Wider results**, hides the settings column, so the notebook and the other results take the whole width of the page; press it again (**Show the settings again**) to get Analyse back. When a step shows two pictures of a landscape page (the scan and the polished ink, the diagrams found and the diagrams only), they are put one above the other at the full width of the notebook instead of side by side.

**■ Stop** (next to Analyse, enabled while an analysis runs) ends it: the steps done so far stay in the notebook, with a note saying where it stopped. A VLM or OCR call already running cannot be cut in half, so it finishes in the background and the analysis stops right after it, without anything more being shown; Analyse can be pressed again at once. The preprocessing cell shows the scan next to the polished ink (the cut text in red), the page survey its diagram regions, the text-only step its blocks, and every other step the detections so far. Skipped steps are greyed out. Click any picture to zoom: the mouse wheel zooms at the pointer, dragging moves the picture, a double-click switches between fit and actual pixels (keys `+`, `-`, `0`, `1`), and Esc closes it. The pictures are kept at the working image's resolution so there is detail to zoom into. From the command line, `drawid analyze page.jpg --steps` writes the same notebook as `<name>_steps.html` (`orchestrator.step_images: true`).

In the web UI the notebook links to its pictures: each one is saved once, as a JPEG in a folder of the analysis under the system's temporary folder (`drawing_identifier_steps`; the app serves that folder only, keeps the last four analyses and empties it when it starts). The notebook is sent again each time a step starts or finishes and at each VLM call. With the pictures inside it, a page of diagrams sent over 100 MB in one analysis, which froze the browser: diagram clicks waited, the progress bar stood still and Stop could not be pressed. It now sends under 1 MB. The `--steps` file keeps its pictures inside, so it opens on its own.

**Step by step** (under Analyse): one button per step, to run the analysis in the order you choose and see what each step does on the result of the others.
- Each click runs that one step on the same analysis, which is kept between clicks; the Steps notebook gets its cell and every result tab shows the analysis as it is now. **■ Stop** works here too.
- The buttons show where you are: **✓** done, **▶** ready (highlighted), **·** needs another step first. Clicking a step that is not ready says which step it needs (e.g. *shapes needs preprocessed first: run preprocess*). A done step can be run again, except preprocess, which is done once.
- Under the buttons: the steps run so far, in order (e.g. `preprocess → triage → shapes`), and what is available for the next ones.
- **✔ Finish** does what the full analysis does at the end (final nesting, tidy ids, the readings built on them) and saves to the database when that box is ticked. **↺ Start over** begins again; uploading another image or changing a setting does it too, at the next click.
- **Diagram rectangles:** after any analysis, full or step by step, the top of the **Steps (notebook)** tab shows the whole working page with the rectangles triage found (D1, D2…), and **beside it, on the right**, the same rectangles as a table: x and y (top-left corner), width and height, in pixels of the working page. The triage cell of the notebook lists them too.
  - **Correct them by hand on the page:** click a rectangle to pick it, drag it to move it, drag one of its handles (the small squares) to resize it, arrows move it a pixel (Shift: ten); **▭ Draw rectangle** then drag on the page adds one round a diagram triage missed; **Delete** (button or key) removes a wrong one; **Ctrl+Z / Ctrl+Y** undo and redo; **Zoom** enlarges the page.
  - **Or type in the table:** the pad and the table always hold the same rectangles, whichever you change.
  - Then press **↻ Re-run triage with these rectangles**:
  - triage uses your rectangles as they are, instead of looking for the diagrams. It does not ask the VLM again; the VLM's earlier description of the page is kept.
  - the earlier cut-out is undone first, and every step built on the old rectangles is marked to be run again.
  - with **then re-run the steps after triage** ticked, the steps after triage run again on the new rectangles: the ones this session had run, or the whole analysis after triage if there was no step session yet (for example after a full Analyse). Steps that cannot run (a VLM step without a VLM) are passed over.
  - separate takes a rectangle you give as it is: no margin around it, and no figure outside it is brought in. A piece of ink that is mostly inside is still kept whole, so a line leaving the diagram is not cut.
- The same is available to code and to the planner: `toolkit.call("triage", {"regions": [[x0, y0, x1, y1], ...]})`.

## The Agents tab and the VLM's own reading

- **Agents tab:** one row per agent, with its step in the workflow from the Workflow tab (`off` when switched off there), the facts it needs and gives, which VLM it would use with the current config, and its parameters. Click a row for details: which agents feed it and which use its output, what re-running it makes stale, and its config section.
- **Edit this agent (Agents tab):** pick an agent, then switch its step on or off, choose its VLM, and change its parameters and its tools' settings in the table (each row shows the default and what it does). **Apply to the workflow** writes them into the workflow that Analyse runs, the same graph as the Workflow tab. Only values that differ from the default are stored. Agents with several steps, such as `topology`, can be edited one step at a time or all together. The VLM choice is the Analyse tab's per-agent VLM. **Reset** puts the agent back to its defaults.
- **VLM interpretation (Analyse tab):** the `vlm_analyst` agent reads each diagram's crop (the whole picture with `text.scope: page`, see "Reading the diagrams first"). Its own answer is kept in `vlm_readings` in the JSON and shown under the detections, before it is merged with them: the model, its summary of the page, the shapes, texts and connections it saw (drawn on the page), and how much of it was merged. When no model is chosen (`auto`), every available VLM reads the picture and each reading is shown side by side; only the first is merged. Set `vlm_analyst.compare: local` to skip the paid cloud models for these second opinions, or `none` to ask only one model.

## Editing the workflow graphically

The analysis is a graph of agents, and the **Workflow** tab shows it as boxes and arrows you edit with the mouse:

* drag a step to move it;
* drag from a step's right-hand dot onto another step to connect them ("runs after");
* click a line to select it, and press Delete to remove the selection;
* double-click a step to switch it on or off;
* use "+ Add step" to add any agent, including a second `shapes` pass with `{"mode": "merge", "relax": true}`;
* use the side panel to rename a step or set its parameters, with hints for each agent.

Each change is checked straight away: the run order, cycles, unknown agents or parameters, and steps placed before what they need.

### The tools of each step

Select a step and its side panel lists the **Tools** the step is made of: the functions and classes it calls, each with a one-line description, its file and line, its settings and its source code ("Show code", read-only). For `preprocess`: `load_image`, `preprocess`, `ImagePolisher`, `PolishParams` (every polishing threshold), `estimate_rotation` and `text_direction_ratio` (when a page counts as lying on its side), `_small_components`, `rotate`, `ROTATIONS`, `stroke_width`, the VLM orientation check and `keep_mask` (cutting out text far from the drawings).

* Each setting shows its current default and what it does; a changed one is marked in blue, and ↺ restores the default.
* **Apply** stores the changed settings in the step as `params.settings`, e.g. `{"preprocess.polish.speck_area": 12, "preprocess.orientation": "90"}`. They apply **to that step only**: a second `topology` step keeps its own. Re-runs that the verifier asks for reuse them.
* The list is in `drawing_identifier/step_tools.py`; defaults and help come from the config and from the comments next to each field, so a new field appears by itself.
* The code is not editable from the browser: change it in the files, then restart the app. **Analyse** (pipeline mode) runs the graph shown, and you can download it as JSON or load one.

![workflow editor](docs/images/workflow_editor.png)

From the command line:

```bash
drawid workflow --out my_flow.json                        # export the default graph
drawid workflow --check my_flow.json                      # validate an edited one
drawid analyze page.jpg --workflow my_flow.json           # or set orchestrator.workflow in the config
```

## Drawings database (Database tab)

Every analysed page can be kept in a local database, laid out so it can be moved to **Azure Cosmos DB** later without changes. Each file has its diagrams and its text zones; each diagram has its own text zones and the interpretations of every tool that read it; each zone has the reading of every engine. Whenever a reading or an interpretation is added, the **consensus** is recomputed.

**What is stored.** One container, three kinds of JSON documents, all with the partition key `/fileId`, so one file and everything that belongs to it sit in one partition:

| `type` | holds |
|---|---|
| `file` | name, SHA-256, the original scan and the upright working page (as image keys), rotation / crop / scale, the analysis summary (EGIF, first-order logic, VLM readings) |
| `diagram` | box on the page and on the original scan, crop, its text zones, `interpretations[]` (tool, EGIF, logic, structure, counts, problems) and `consensus` |
| `textZone` | box on the page and on the original scan, crop, the diagram it belongs to, `readings[]` (engine, text, confidence, time) and `consensus` |

Images are not put in the documents (Cosmos items are limited to 2 MB). They are saved once, by content hash, in a blob folder (`data/db/blobs/<ab>/<sha256>.png`), and the documents keep the key, which maps onto Azure Blob Storage. The local database is SQLite in `data/db/drawings.sqlite`; `data/` is git-ignored.

**How to use it.**
1. Tick **Save to the drawings database** (on by default) and click Analyse. The file, its diagrams and the text found by the analysis are saved. Analysing the same file again updates it: nothing is duplicated, and what a person typed is kept.
2. In the **Database** tab, pick the file. Diagrams are drawn in blue, zones in the colour of their consensus.
3. **Select a text zone**: click two opposite corners on the page, then **Process the selected text**. The zone is cropped, stored, and read by the consensus cascade (local OCR first, then bigger models only if they disagree), or by the engines you choose; tick **Ask every engine** to have them all read it. Each engine's reading is listed with whether it agrees. A zone inside a diagram is linked to it.
4. Type the right text and **Save my reading** when the engines are wrong: a person's reading always wins.
5. For a diagram, the interpretations come from the analysis (`pipeline`), from each VLM that read the whole page (`vlm:<model>`), from a VLM asked about the diagram crop alone (**Interpret the diagram with this VLM**, `vlm-crop:<model>`), and from you (**Save my interpretation**, as EGIF).

**Consensus rules.**
- *Text:* the same weighted vote as the Benchmark tab; engines of one family count once. Status: `consensus`, `best_effort` (no agreement), `single` (one engine), or `confirmed` (a person).
- *Diagrams:* each interpretation is reduced to a canonical form (the EGIF with the items of each area sorted and the variables renamed, or the nesting of the shapes when there is no EGIF), so two tools that drew the same graph in a different order agree. Interpretations are grouped by similarity; there is `consensus` when enough tool families agree (`consensus.min_agree`, `consensus.agreement`), `disputed` otherwise, `single` with one tool, and `confirmed` when a person gave one.

**From the command line.**

```bash
drawid db add page.jpg --analyse        # store (and analyse) a page
drawid db list                          # files with their counts
drawid db show f-1a2b...                # a file, its diagrams and text zones
drawid db zone f-1a2b... 433 268 617 309 --all   # select a zone (page pixels) and read it with every engine
drawid db correct f-1a2b... tz-... "mortal"      # a person's reading
drawid db export out/drawings.jsonl     # every document, one per line
```

**Moving it to Azure Cosmos DB.**
1. `pip install "drawing-identifier[azure]"` (or `pip install azure-cosmos`).
2. Put `COSMOS_ENDPOINT=https://<account>.documents.azure.com:443/` and `COSMOS_KEY=...` in `.env`. They are read from the environment only and never written to the config.
3. `drawid db push` copies every document to the database `drawings`, container `items` (created with partition key `/fileId` if missing; names under `database:` in the config). Pushing again updates the same documents.
4. Upload the images with the same keys, e.g. `azcopy copy "data/db/blobs/*" "https://<account>.blob.core.windows.net/<container>" --recursive`.

To work directly against Cosmos instead of the local file, set `database.url: cosmos`. `drawid db export` writes the JSONL that the Azure data migration tools import, and is also a plain backup.

Not tested yet: the Cosmos code was only checked against a stand-in for the `azure-cosmos` client, not a real Azure account.

## Searching the diagrams (Search tab)

Every diagram in the database can be found by its **words** (`mortal man`), a **sentence**
(`every human dies`) or a **graph in EGIF** (`~[ [*a] (man a) ~[ (mortal a) ] ]`, the same graph
whatever its variable names). Leave the query empty to list the diagrams that pass the filters:
consensus status, kind of diagram, number of cuts.

1. **Records.** Each diagram becomes one record: its words, the agreed EGIF and formula, the
   meaning and kind the VLMs or a person gave, and the consensus status (`search/records.py`).
2. **Embeddings.** Each record is embedded with a sentence-transformers model, `all-MiniLM-L6-v2`
   on your GPU, or with hashed n-grams when the package is missing (`search/embedders.py`).
3. **Reranking.** The 50 nearest diagrams are scored again on vector, words, logic (canonical EGIF)
   and trust, plus a cross-encoder when installed (`search/rerank.py`). Each result shows the
   signals that put it there.

The index is refreshed from the database before every search, and only changed diagrams are
embedded again. From the command line: `drawid db search "every man is mortal" --status confirmed`,
`drawid db index`. Install the semantic models with `pip install -e ".[search]"` (`start.bat`
does it). The settings are in the `search:` section of the config.

## The Diagrams tab, section by section

1. **Diagrams found**: each diagram on its own picture; click one to open it everywhere below.
2. **Segments of the picked diagram**: its picture with its shapes, lines and texts; click one (or pick
   it in the list) to point it out and see its values. **⬇ PNG** / **⬇ JPG** download the picture.
3. **Correct the diagram**: the one editor. Click an element to see and type its values, drag it,
   drag its handles to resize it, draw new ones (ovals, heavy or thin lines freehand, text boxes with
   their words), Delete removes it, Ctrl+Z undoes. A word found as two boxes: resize one round the
   whole word and delete the other; a line found only in part: draw it again and delete the old one.
   **✔ Apply the corrections to the analysis** writes the elements back into the diagram's segments
   (an element left as found keeps its segment exactly; line ends are attached again to the words or
   ovals they touch) and reads the diagram again: its picture, segments and EGIF follow.
   **↶ Undo the last apply** goes back.
4. **Save it as a test case**: the case's name, label, expected words and EGIF; the elements are the editor's.
5. **Reuse it to fine-tune the models**: **➕ Add to the training set** writes the corrected diagram
   into a folder (default `data/corrected`), **⬇ Prepare the training sample (.zip)** downloads the same
   files: `images/<page>_<D>.png` (its picture), `annotations/<page>_<D>.json` (its full
   segmentation, EGIF and where it comes from), `labels/<page>_<D>.txt` (YOLO segmentation labels) and
   `vlm_train.jsonl` (one chat record per diagram: the analysis prompt and the JSON answer the VLM
   analyst expects; a diagram saved again replaces its record). Fine-tune the local VLM on them with
   `drawid finetune-vlm --data data/corrected`.
6. **Re-process it alone, with your own settings** (below).
7. **How the VLMs read it**: every VLM's check of the diagram, readings compared.

## Re-process one diagram alone, with your own settings (Diagrams tab)

Pick a diagram in the **Diagrams** tab, then open **🔁 Re-process this diagram alone, with your own settings**.

- **What runs:** the whole workflow on that diagram only. Its picture is put on blank paper the size of
  the page, at its own place, so it keeps the page's scale and pen width (most thresholds scale with
  it), and triage is told where the diagram is. Nothing else of the page is there, so a setting you
  change shows its effect on that diagram alone, usually in a second or two without a VLM.
- **The settings**, each starting at the page analysis's value: the VLM (*none* for the classical steps
  only), the text reading, the shape detector, the smallest shape, how far gaps in outlines are
  closed, how well an outline must fit an ellipse, the shortest line, what counts as a heavy line,
  how far a line may bulge, how near an oval ink is not a line, the lines of identity, how near line
  ends join, whether ruled lines are removed, and the **pen width** (0 = the page's, as measured).
  **More settings** takes any other setting of the config, one per row: `key = value`
  (`shapes.keep_subregions = true`, `preprocess.polish.speck_area = 8`).
- **▶ Re-process** runs it (**■ Stop** ends it); **↺ Settings of the page analysis** puts every setting back.
- **Download** the diagram's picture (with its segments), or a run's picture, with **⬇ PNG** or **⬇ JPG** under it
  (named after the page and the diagram, e.g. `page_D3.png`); the picture's corner keeps only full screen.
- **Every run is kept** in a table to compare: the first row is what the page analysis found in the
  diagram, then one row per run with the settings it changed, the shapes, lines and texts it found,
  and its EGIF. The last run is shown with its detections, its segments, its EGIF and logic, and its
  steps (*Steps of the last run*). Picking another diagram starts a new table.
- The page's own analysis is not changed. (Alone, a diagram may come out a little differently than on
  the whole page, even with the same settings: the page row shows by how much.)

In the **Steps** notebook, each step's bullets end with **OpenCV:**, saying which OpenCV functions
the step uses, on what and why (or that it does not use OpenCV, e.g. the VLM steps).

## Your own test cases (Test cases tab)

Mark the diagrams of a page yourself, and the app checks whether its analysis finds the same ones.

1. In the **Test cases** tab, open **New case**, give it a name and upload the page.
2. Click two opposite corners round a diagram, optionally type its label, its EGIF and its words,
   then **Mark the selected box**. Repeat for every diagram; **Unmark** removes one.
   **Start from the app's diagrams** marks what the app finds now, for you to correct (the case is
   only a fair test once you have corrected it).
3. **Expected lines, ovals and texts.** Pick the diagram in **Marked diagrams**: it opens, enlarged and
   upright, in the **drawing pad** under the page, with the list of its elements beside it
   (`O1 · oval`, `L1 · heavy line`, `T1 · text “man”`…; the same names are written on the pad and on the page).
   The colours: **green** an oval or any closed shape (a cut), **red** a heavy line (line of
   identity), **blue** a thin line, **purple** (dashed box) a text: where a word or a group of words
   is written, and what it says.
   - **One element per segment:** a diagram added from the Analyse tab's **Diagrams** (*Add this
     diagram to a test case*) starts with every segment the app found in it, as many as its
     *Segments of D…* list: each shape as an oval, each line, and **each text as a text box with the
     words the app read** (empty when it could not read them). Correct them to what is really there.
   - **A text's words:** pick it and type them in **Words** beside the pad; the list and the pad show them.
   - **Click an element** (on the picture or in the list) and its values appear beside the pad: its
     kind, and for an oval or a text its centre, width and height, for a line its two ends (and its length),
     in pixels of the scanned image. **Type new values** and the element follows at once.
   - **Drag it** to move it (an oval from anywhere inside it, a line from anywhere along it); drag
     one of its **handles** (the small squares) to resize it, or to move one end of a line. The
     arrow keys move the picked element a little (Shift: ten times more).
   - **Draw new ones by hand:** choose ◯ *Draw oval*, ━ *Draw heavy line*, ─ *Draw thin line* or
     ▭ *Draw text box* and draw on the picture: an oval round what you drew; a text box where you
     dragged (then type its words); a heavy or thin line **freehand**, keeping
     the path you drew, curves included (simplified to the points that matter). Dragging a line moves
     the whole curve; dragging one of its ends, or typing an end's value, bends the whole curve along.
     The curve is saved with the case (`path` in the case file, with `a` and `b` its ends) and drawn
     on the Test cases tab's pictures; the comparison with the app's lines still goes by the two ends.
     Roughly is enough. Or use **Add** beside the pad: a new one in the middle of the diagram.
   - **Delete** (the button, or the Delete key) removes the picked element; **Ctrl+Z** / **Ctrl+Y**
     undo and redo; **Zoom** enlarges the picture for small details.
   - **⟲ / ⟳** under the pad turn a page scanned on its side. The turn is saved with the case, and
     the page is shown with it (clicks on the page still land on the right place of the file).

   All of this happens in the browser, at once. Press **Save the drawing** to save it in the case.
   Each diagram keeps its changes while you open another one, until you save them or press **Undo
   the changes** (back to what is saved).
4. **Run this case** analyses the page with the current settings and the workflow drawn in the
   Workflow tab, and shows your boxes in green and the app's in blue (orange when extra).

**From the Analyse tab:** after an analysis, pick a diagram in **Diagrams** and open **Add this
diagram to a test case**. The form starts with what the app found in that diagram: its words, its
EGIF, and the same element editor: the diagram enlarged and turned upright as the analysis turned
the page, the app's lines and ovals drawn over it, and the list of them beside it with the app's
names (`O1 · oval · the app's S1 ellipse`). The list holds the lines and shapes of the segments
shown above it; the texts among the segments (T1, T2…) are the **Expected words**. Correct it to what
is really drawn on the pad (click, type, drag, draw, as above), pick a case or type a new name (a new case is made from the
analysed page), and press **Add to the test case**. Go from diagram to diagram in the gallery: each
one keeps your changes (and its words and EGIF) until you add it, and the message names the diagrams
changed but not added yet. The form can be opened while the analysis still runs, or between two
steps: what you did not change follows what the app reads next, what you changed stays. A new
analysis of the page starts afresh. A turn chosen for one diagram is used for the others and saved
with the case. Adding the same diagram again replaces it instead of marking it twice. A case of
another page (another image size) is refused.

**The drawing pad is a React component** (`frontend/element_pad`), placed in the Gradio page with
`gr.HTML`. It is bundled, React included, into `drawing_identifier/resources/element_pad.js`, which
is committed: nothing has to be installed to use it. To change it, install Node.js, then
`cd frontend/element_pad`, `npm install`, edit `src/`, `npm run build` (rewrites the bundle) and
`npm test` (checks that its geometry agrees with the server's).

Each of your diagrams is paired with one of the app's by box overlap (IoU):

| Result | Meaning |
|---|---|
| ✅ found | overlap of at least `testcases.found_iou` (0.5) |
| 🟡 similar | the right place, the wrong size (overlap from `similar_iou`, 0.2) |
| 🟠 merged | inside a diagram of the app that already holds another of yours: two diagrams cropped as one |
| ❌ missed | nothing of the app there |
| ➕ extra | a diagram of the app where you marked none |

The score is an F1 where a similar diagram counts half. A case **passes** with a score of at least
`testcases.min_score` (0.8), no diagram missed or merged, and:
- where you wrote the **words**: the app's words with a similarity of at least
  `testcases.min_text_similarity` (0.7; 1 − character error rate);
- where you drew the **lines**: an F1 of at least `testcases.min_line_score` (0.75). An app line
  is your line when both its ends are within `testcases.line_tolerance` (15%) of the diagram's
  longer side from your ends, whichever way round; heavy where you said thin (or the reverse) counts half;
- where you drew the **ovals**: an F1 of at least `testcases.min_oval_score` (0.75). A closed shape
  of the app is your oval when their boxes overlap (IoU) by at least `testcases.oval_iou` (0.5),
  whatever its outline: in an existential graph every closed curve is a cut;
- where you marked the **texts**: an F1 of at least `testcases.min_text_score` (0.75). A text of
  the app is your text when their boxes overlap (IoU) by at least `testcases.text_iou` (0.3; word
  boxes are small and drawn roughly); where you typed a text's words, the app's words there must
  be at least `testcases.min_text_similarity` (0.7) alike, on average over your texts.

When you gave an EGIF, the app's reading of that diagram is shown next to it (order of items and
variable names do not matter), but it does not decide the result. A failed case says why
("D1: lines 1/2 found…", "D1: texts 1/2 found…"), and after a run the lines, ovals and texts it did not
find turn red on the page.

The cases are plain folders, `testcases/<name>/` with the image and `case.json` (boxes in the image
file's own pixels), so you can commit them with the code. The same cases run from the command line,
which exits with 1 when one fails:

```bash
drawid testcase add peirce-p12 page.jpg --box 120 80 640 410 --box 150 500 700 900
drawid testcase add peirce-p12 --box 90 80 400 200 --text "man disgraced" --lines "95,140 -> 180,140 heavy" --ovals "170,110 -> 390,170"
drawid testcase run                 # all cases, with the config's VLMs
drawid testcase run --no-vlm --json results.json
drawid testcase list | remove NAME LABEL | delete NAME
```

The test suite also runs every case in `testcases/` with the image processing alone
(`tests/test_testcases.py::test_kept_case_passes`), so a change that breaks one of your pages fails
the tests. `testcases/two_diagrams_rotated` is an example.

## Synthetic training data

<img src="docs/images/synthetic_0.jpg" width="49%"> <img src="docs/images/synthetic_1_gt.jpg" width="49%">

`drawing_identifier/synthetic` renders pages from a random **scene graph** modelled on the examples:

* **shapes:** nested containers ("cuts") up to depth 4, laid out concentrically or side by side; ellipses, circles, rectangles, rounded rectangles, triangles, diamonds and polygons; Venn-style overlaps
* **hand-drawn look:** smooth wobble, pen lifts, overshoot and small gaps where the outline closes, varying pen pressure
* **labels:** inside shapes (letters, subscripts, predicate words from Peirce's notebooks) and next to them
* **connections:** heavy lines of identity between labels (curved or elbowed, some branching into three ends, some dangling), shape-to-shape lines and arrows, and arrows between diagrams
* **distractors:** paragraphs of handwriting (20 handwriting fonts, or pen-restroked OpenCV fonts), crossed-out lines, scribbles over shapes, bleed-through from the back of the page
* **paper and scanning:** ruled paper with margins, two-page spreads with a gutter, stains, microfilm frames, skew, 90° rotations, grayscale or high-contrast film, blur, noise and JPEG artefacts

The ground truth is exact, because the generator knows what it drew. Every page comes with a full `DiagramGraph`: polygons, nesting, text with transcriptions and placement, and connections with their attached ends.

```bash
drawid synth --preview 6 --out outputs/preview          # look at a few pages + ground-truth overlays
drawid synth -n 5000 --out data/synth --workers 8       # ~0.35 s/page/core
```

| output | for |
|---|---|
| `images/{train,val}`, `annotations/{train,val}/*.json` | everything (ground-truth graphs) |
| `labels/` + `data.yaml` | **YOLO-seg** detector (11 classes: 7 shape types, scribble, line, arrow, text) |
| `coco_{train,val}.json` | any COCO instance-segmentation trainer (Detectron2, MMDet …) |
| `vlm_{train,val}.jsonl` | **VLM fine-tuning**: chat samples whose answer is exactly the JSON the `vlm_analyst` agent asks for |
| `ocr/{train,val}` + `.tsv` | handwriting crops with transcriptions (TrOCR-style fine-tuning) |

## Training the local models

```bash
# 1. shape / line / text detector (YOLO-seg). CPU works for small runs; use a GPU for real ones
drawid train-detector --data data/synth/data.yaml --epochs 50 --imgsz 1024 --device 0
drawid analyze page.jpg --detector cv+yolo --weights models/detector.pt

# 2. a local VLM that speaks the agents' JSON (LoRA on Qwen2.5-VL by default; needs a GPU)
drawid finetune-vlm --data data/synth --base Qwen/Qwen2.5-VL-3B-Instruct --out runs/vlm-lora
drawid analyze page.jpg --vlm local-finetuned          # profile points at runs/vlm-lora
```

## Evaluating and comparing VLMs

```bash
drawid eval --data data/synth --split val --limit 50 --no-vlm
drawid benchmark --data data/synth --vlm none --vlm claude --vlm ollama-qwen --vlm local-finetuned --limit 30 --report outputs/bench.md
```

Predictions are mapped back to the original pixel coordinates (undoing crop, scale and rotation) and matched to the ground truth. The benchmark reports:

* shapes: precision, recall and F1 (mask IoU ≥ 0.5, Hungarian matching), plus exact and family type accuracy
* containment F1
* text: detection F1, CER and exact-match rate, and accuracy of "inside which shape"
* connection F1, on the pairs of elements each line joins
* seconds per image

### Results so far

Held-out synthetic pages: 50 validation pages of a 500-page set, with no VLM. The local detector is a YOLO11n-seg trained for 30 epochs on the 450 training pages, on CPU at 800 px (about 2.5 h on 4 cores):

| system | shapes P/R/F1 | type acc | family acc | containment F1 | texts F1 | text CER | inside acc | connections F1 | s/img |
|---|---|---|---|---|---|---|---|---|---|
| classical CV | 0.89/0.85/0.87 | 0.91 | 0.95 | 1.00 | 0.66 | - | 0.96 | 0.17 | 0.60 |
| CV + local YOLO | 0.90/1.00/0.95 | 0.91 | 0.95 | 0.98 | 0.67 | - | 0.93 | 0.21 | 1.00 |
| local YOLO only | 0.99/0.99/0.99 | 0.91 | 0.96 | 0.90 | 0.66 | - | 0.77 | 0.23 | 0.82 |

* The trained detector closes most of the classical detector's gaps on shapes: recall goes from 0.85 to 1.00 with `cv+yolo`.
* Classical outlines give tighter polygons and therefore better nesting, which is why `cv+yolo` is recommended over `yolo` alone.
* Reading the text (CER) and connections need a VLM. Without one, the text is located but not read.

The detector also transfers to the real scans. On `rotated_nested_rectangles.jpg`, `cv+yolo` finds the large nested rounded rectangles and nested ovals that the classical pass alone misses. It also fires a few false "scribble" detections:

![classical CV + trained detector](docs/images/example_cv_yolo_overlay.jpg)

To reproduce:

```bash
drawid synth -n 500 --seed 7 --out data/synth500
drawid train-detector --data data/synth500/data.yaml --epochs 30 --imgsz 800 --device cpu
drawid benchmark --data data/synth500 --vlm none --limit 50 --detector cv+yolo --weights models/detector.pt
```

## Output schema (abridged)

```json
{
  "image": {"width": 1427, "height": 865, "rotation": 0, "crop": {...}, "scale": 1.0, "stroke_width": 1.8},
  "is_drawing": true,
  "shapes": [{"id": "S5", "type": "ellipse", "bbox": {...}, "polygon": [[x, y], ...], "parent_id": null, "depth": 0,
              "text_inside": ["T25"], "text_near": ["T9"], "crossed_out": false, "confidence": 0.92, "source": ["cv", "vlm"]}],
  "connections": [{"id": "C3", "type": "line", "heavy": true, "path": [[x, y], ...],
                   "endpoints": [{"point": [x, y], "text_id": "T25", "shape_id": "S6", "attachment": "text"}, ...],
                   "crosses": ["S6"], "label_ids": []}],
  "texts": [{"id": "T25", "text": "loves", "placement": "inside", "inside_shape_id": "S5", "near_shape_ids": ["S6"], "crossed_out": false}],
  "relations": [{"type": "contains", "subject": "S5", "object": "S6"}, {"type": "connected", "subject": "T25", "object": "T27", "via": "C3"}],
  "summary": "...", "notes": [...], "trace": [{"step": 3, "agent": "shapes", "message": "...", "seconds": 1.8}]
}
```

## Reused from the earlier scripts

These parts come from the earlier version of the project. Each was cleaned up, fixed where needed and made optional. The defaults behave as before.

| Piece | Where | How to use |
|---|---|---|
| **Oval ensemble** (spiral v6): 12 traces in two families (raw scan and cleaned ink), clustered and scored by agreement, with random-search tuning of the aggregation policy | `vision/oval_ensemble.py` | `--detector cv+spiral` (UI radio too). Train a policy with `drawid tune-ovals --data data/synth --trials 200 --out oval_policy.json`, then set `shapes.spiral_policy`. |
| **Prose cleaner** (`clean_eg`): keeps ink near ovals and lines and drops paragraphs | `vision/clean.py` | `drawid clean page.jpg --debug`, or `preprocess.clean_prose: true` before analysis |
| **Line vs. cursive test**: runs per scanline | `vision/lines.py` | always on (`LineParams.max_runs`) |
| **CRAFT text regions** (via EasyOCR) | `vision/text_layout.py` | `text.regions: craft` (slow on CPU, about 1.5 min per page) |
| **More local engines**: SmolVLM 256M/500M/2.2B, TrOCR with token confidence, Tesseract with a custom language or model folder, upscaled and thickened variants | `transcription/engines.py` | ids such as `smolvlm:500m`, `trocr:<folder>` or `tesseract:psm7:eg@models/tessdata`, in the Benchmark tab or in `consensus.extra_engines` |
| **Corrections loop**: "Save as correction" in the Benchmark tab writes `<dir>/images/*.png` and `manifest.jsonl` | `transcription/corrections.py` | `drawid ocr-dataset --synthetic data/synth --corrections data/corrections --out data/ocr` (corrections are repeated 3×) |
| **OCR fine-tuning** | `training/finetune_tesseract.py`, `training/finetune_ocr.py` | `drawid finetune-tesseract --data data/ocr --base tessdata_best/eng.traineddata`; `drawid finetune-ocr --data data/ocr --engine trocr\|smolvlm` (SmolVLM uses LoRA merged into the weights; GPU recommended) |
| **Search index**: one document per shape (text, nesting, connections), hash-3gram vectors; human corrections survive re-indexing | `index.py` | `drawid index pages/ --store data/index`; `drawid search loves --min-depth 1`. Local folder by default; `--store qdrant:<dir>` or `--qdrant-url` for Qdrant |
| **Generator realism**: shaded (odd-parity) areas, shapes cut by the page edge, ink blobs | `synthetic/generator.py` | `SynthConfig.p_shaded / p_edge_clip / p_blobs` |

Fixed while porting:
* v6 traces passed a `family` argument that `Trace` no longer had.
* The SmolVLM collator measured the prompt length without the image tokens, so it trained on part of the prompt. It now reuses `VLMCollator`.
* The ensemble's ink-support check rejected every bridged contour on small pages. It now also tests the cluster's median ellipse, which lies on the stroke.

What the measurements say (in this container):
* **Oval ensemble:**
  * on synthetic pages, it is weaker than the CV detector on its own, and the fusion is roughly neutral;
  * on the real scans it recovers ovals the CV detector misses or labels `region`. That is why it is an opt-in detector token and not the default.
* **Tesseract fine-tuning on synthetic crops** made it *worse* on held-out crops:

  | Model | Mean CER |
  |---|---|
  | base `eng` fast | 0.92 |
  | base `eng` best | 0.82 |
  | fine-tuned, 300 iterations | 1.42 |
  | fine-tuned, 3000 iterations | 2.57 |

  The rendered fonts are too far from the real hand. Fine-tune on *corrections* from real scans, mixed with only a little synthetic data, and check against the base model with the Benchmark tab before using the result.

## Limitations

* The classical shape detector is a high-precision **proposal generator**. Outlines with large pen gaps, heavily crossed nested rectangles, or ovals buried under text are often missed or come out as `region`. That is what the VLM agents and the trained detector are for.
* Telling handwriting from connectors geometrically is hard when lines touch letters. Connection recall without a VLM is low.
* Without a VLM, text is located but only read by local OCR (Tesseract, EasyOCR, TrOCR). These engines read printed or neat handwriting well, but they can't read 19th-century cursive. On the example scans the consensus cascade correctly reports `best_effort`: that is the signal to escalate to VLMs.
* The VLM fine-tuning script is written for Qwen2.5-VL-style processors and needs a GPU. It was not run end to end in this repository's CI environment (no model download access).

## Code style (Clean Code)

The code follows the rules of Robert C. Martin's *Clean Code*:

* **Small functions that do one thing.** Long functions are split into named steps. For example, the shape detector has one method per step, and each Gradio tab is built by layout functions plus one handler class.
* **Names instead of comments and magic numbers.** Thresholds are named constants or fields of a parameter object (`PolishParams`, `OrientationParams`, `CleanParams`…), and every function has a docstring that says what it does and why.
* **Few arguments.** Long argument lists became objects:
  * training options: `VLMTrainingOptions`, `OCRTraining`, `DetectorTraining`, `TesseractTraining`;
  * the Benchmark tab's inputs: `_Form`;
  * the Analyse tab's choices: `AnalyseChoices` (in `ui_analysis.py`).
* **No duplication.** Shared helpers are written once (for example `drop_dangling_references` and `ui_components.Components`).

| Measure | Before | After |
|---|---|---|
| Functions longer than 40 lines | 50 | 1 |
| Functions longer than 25 lines | 113 | 50 |
| Functions with more than 6 arguments | 25 | 10 |
| Functions (over 3 lines) without a docstring | 365 | 0 |
| Average cyclomatic complexity (radon) | B (5.1) | A (3.7) |
| Functions graded D, E or F | 27 | 0 |

**What stayed the same:** the refactor did not change behaviour. This was checked against the code before the refactor:
* the full analysis output of every example page, with every option;
* synthetic pages and datasets, byte for byte;
* the output of every `drawid` command;
* the training calls, made against stand-in libraries;
* the consensus votes;
* the web UI, tab by tab in a browser;
* the test suite.

**For Python callers,** the training functions now take an options object instead of many keyword arguments, for example `finetune_tesseract(dataset, base, out, TesseractTraining(iterations=400))`. The `drawid` commands and their options are unchanged.

### Second pass: *Refactoring* and *Clean Code*

A second pass also followed Martin Fowler's *Refactoring*. Each change is one named refactoring, checked before the next:

* **Split a module into a package:** `testcases.py` (950 lines) and the two editor modules became `testcases/`, one module per job: model, store, found, compare, report, view, drawing, editor (the drawing pad's modules have since been replaced by the React pad).
* **Replace Primitive with Object:** a test case's view (a dict of six numbers) is a `View` value object. Its methods map points between the file and the picture shown.
* **Combine Functions into Class:** a page's detections are drawn by `_Marker`, a test case's marks by `_Canvas`, and a page's diagrams are read for a test case by `_AnalysedPage`.
* **Extract Function:** long or deeply nested functions are split into named steps. Examples:
  * the JSON scanner for VLM answers;
  * the word vote of the transcription consensus;
  * the EG reader's lines of identity;
  * the vote over a diagram's readings.
* **Introduce Parameter Object:** the test-case store takes an `ExpectedDiagram` instead of positional strings.
* **Replace Magic Literal:** the Test cases tab works out how many outputs each event has from its layout, and checks the counts when the tab is built.
* **Keyword-only arguments** where a call with many options was easy to get wrong: `generate_dataset`, `build_ocr_dataset`, `find_diagrams`, `steps_html`.

| Measure (same script before and after this pass) | Before | After |
|---|---|---|
| Functions | 1863 | 2010 |
| Cyclomatic complexity over 12 | 47 | 6 |
| Cyclomatic complexity over 20 | 2 | 0 |
| Highest cyclomatic complexity | 28 | 15 |
| Nested more than 4 deep | 7 | 2 (flat `if`/`elif` chains) |
| More than 6 arguments | 17 | 14 |

Most functions that still take more than 6 arguments are either Gradio event handlers, whose arguments are the tab's inputs, or drawing primitives that take a shape's kind and box.

**Behaviour is unchanged.** 5,587 recorded outputs are identical before and after this pass, and the test suite passes. They cover:
* the analyses of the example pages and the step notebook's HTML;
* synthetic pages and datasets;
* the `drawid` commands;
* consensus votes and VLM answer parsing;
* test-case comparisons.

### Third pass: *The Pragmatic Programmer*, *A Philosophy of Software Design*, *Refactoring*, *Clean Code*

This pass looked for what the first two left. What each book pointed at, and what changed:

* ***A Philosophy of Software Design* (deep modules, information hiding).** 17 helpers named as private (`_…`) were used by other modules, most through imports hidden inside functions to dodge circular imports. Each became a deliberate, documented interface in the module that owns the knowledge:
  * `ui_analysis.py` is new: what the Analyse tab *does* (its choices, the config, running the analysis, filling every view), apart from `ui.py`, which only lays the tab out. The step-by-step panel and *Re-process it alone* now import it at the top instead of reaching into `ui.py`.
  * `ui_live.run_in_tab` runs work in the background for one browser tab, so that tab's Stop button ends it. Analyse, each step button and *Re-process it alone* each repeated this start / register-for-Stop / yield-while-running loop; now they call it. The pass-through `_registered` is gone.
  * `evaluation.PageTransform`: the one place that maps the working page to the file's pixels and back (`to_file`, `to_page`, `box_to_file`). The database had a third copy of the same turn/scale/crop arithmetic (`page_to_original`), which now delegates to it.
  * `vision.topology.attach_endpoints`, `testcases.found.found_shape` / `found_line` / `found_text`, `synthetic.dataset.yolo_lines`, `progress.stop_event`, `ui_element_pad.bundle_url`: the helpers other modules needed, now public, with their index or internals still hidden.
* ***The Pragmatic Programmer* (DRY: one place for each piece of knowledge; orthogonality).**
  * "The part of a graph that is one diagram" was in the *database* package, so the test cases, training samples and editor all depended on `db`. It is now `DiagramGraph.part` / `DiagramGraph.diagram_part`.
  * "The EGIF of one diagram", written three times with its `try/except`, is now `eg.diagram_egif`.
  * The edit distance had two copies. `evaluation.cer` is now the one in `transcription.metrics`.
  * The safe-file-name rule and the page stem had two copies. Both are now in `file_names.py`, so a diagram downloaded and saved as a training sample gets the same name.
  * The two outline tests of the diagram finder shared their blob loop. It is now `_figure_sized_blobs`.
* ***Refactoring* (named refactorings, one at a time, behaviour kept).**
  * *Move Function*: the Analyse logic went into `ui_analysis.py`, the graph parts into `schema.py`, and `diagram_egif` into `eg.py`.
  * *Introduce Parameter Object*: the test-case form's seven values, which travelled together through four handlers (a data clump), are `ui_diagram_case.CaseForm`.
  * *Extract Function* / *Extract Class*:
    * `graph_from_draft` is split into `_Corrections` (what each pad element becomes) and `_replace_segments`;
    * `HuggingFaceBackend._load` is split from `_load_weights`;
    * `build_app` is split from `_connect_diagrams_tab`, and `_analyse_controls` from `_analysis_options`.
  * *Remove Dead Code*: a `HELP` text in `ui_stepwise.py` was defined twice; the first one was never used.
* ***Clean Code*.** Names say what things are (`PageTransform.to_page` instead of `back`; `found_text`). Every new function has a docstring that says what it does and why.

| Measure (same script before and after this pass) | Before | After |
|---|---|---|
| Private (`_…`) names imported by other modules | 17 | 0 |
| Copies of the page ↔ file coordinate arithmetic | 3 | 1 |
| Copies of "the EGIF of one diagram" | 3 | 1 |
| Repeated 6-line code blocks (not counting import lists) | 6 | 0 |
| Functions longer than 40 lines | 8 | 4 (UI layouts and the default workflow's table) |

**Behaviour is unchanged.** These outputs are the same, with timings left out, before and after this pass:
* the full analysis of every example page;
* the step notebook's text;
* the diagrams as the test cases see them;
* the DOT, Mermaid and text descriptions;
* every diagram's training sample;
* a synthetic page.

The test suite passes and the web UI was checked in a browser. The one visible difference is in what `diagram_name` returns: it is now safe as a file name (`logic_III_D2` instead of `logic III_D2`). The downloaded file already had that name.

## Project layout

```
drawing_identifier/
  agents/        base (Agent, blackboard), parts (one picture per diagram, cut out by separate), perception agents, VLM agents, diagram check (every VLM checks each diagram), logic (existential graphs), orchestrator (makes and runs the agents), lc_tools (the agents as LangChain tools), planner (the VLM planner, a LangChain chain), lc_graph (LangGraph runner), result (AnalysisResult)
  vision/        image_utils (load_image, rotate, estimate_rotation, ImagePolisher: crop, resize, flatten, binarise, specks, rules), preprocess (orientation, stroke width),
                 shapes, lines, text_layout, topology, geometry, oval_ensemble, clean, text_blocks
  vlm/           backends (anthropic, openai/compatible, gemini, ollama, hf, mock) + registry
  synthetic/     hand-drawing primitives, handwriting, scene generator, dataset exporters
  transcription/ engines (every VLM + Tesseract / EasyOCR / TrOCR), metrics, consensus cascade, segment benchmark, corrections
  training/      YOLO detector training/inference, VLM LoRA fine-tuning, Tesseract / TrOCR / SmolVLM OCR fine-tuning
  export/        overlay renderer, DOT / Mermaid / text description
  index.py       per-shape search index (local store or Qdrant)
  search/        diagram search: records from the database, embedders, reranker, engine (Search tab, drawid db search)
  evaluation.py  metrics, coordinate mapping, VLM benchmark
  prompts.py     prompts + the JSON contract shared by agents and fine-tuning data
  db/            drawings database: documents (file / diagram / textZone), stores (SQLite, Cosmos), blobs, consensus, interpret (each tool's reading of a diagram), repository (DrawingDB)
  cli/           drawid commands, one module per group: analysis, evaluation, data, database, testcases, training
  testcases/     test cases marked by a person: model, store, found (the app's diagrams), compare, report, view, drawing
                 editor.py (+ ui_element_editor.py, ui_element_pad.py): the test case editor: the diagram's elements as the drawing pad edits them, and the turn
                 legend.py: the elements' colours and names in words
  eg.py          existential-graph interpreter (EGIF + first-order logic)   workflow.py  editable agent workflow
  ui.py (the Analyse tab's layout), ui_analysis.py (what Analyse does: its choices, running it, every result view), ui_live.py (a run in the background the Stop button can end), ui_bench.py (Benchmark), ui_database.py (Database), ui_testcases.py (Test cases), ui_agents.py (Agents), ui_workflow.py + resources/workflow_editor.* (Workflow),
  ui_diagram_view.py (a picked diagram, its segments and the values of the one clicked), ui_diagram_case.py (its "Add to a test case" form), ui_element_pad.py (the drawing pad: React, in frontend/element_pad), ui_uploads.py (Windows: a file being sent is never overwritten),
  ui_vlm.py (VLM readings panel), ui_progress.py (progress bar), ui_components.py (shared component bag)
  progress.py    progress events   step_tools.py  the tools and settings shown for each workflow step   file_names.py  how files saved for a diagram are named
configs/example.yaml   examples/images   testcases/ (your marked pages)   scripts/download_fonts.py   tests/
```

```bash
pytest          # about 270 tests (a few skipped without Tesseract / its training tools); scripted mock VLMs exercise the agent loop and the consensus cascade
```
