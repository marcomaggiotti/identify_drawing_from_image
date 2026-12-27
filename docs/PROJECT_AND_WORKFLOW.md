# Hand drawing identifier: the project and its workflow

## What the project does

The project reads scanned pages of handwritten notebooks, such as Charles S. Peirce's logic
manuscripts, and finds the **hand-drawn diagrams** on them, above all **existential graphs**:

- ovals (*cuts*);
- heavy lines (*lines of identity*);
- the words written inside and around them.

For each diagram it gives:

- **the drawing as structure**: the shapes, what is inside what, the lines and what they join,
  and the words;
- **its meaning**: the existential graph in EGIF and the equivalent first-order logic formula;
- **several independent readings** by vision-language models (VLMs);
- **an agreed reading** (consensus) between all the tools, and a person's correction always wins;
- **a database record**, ready for Azure Cosmos DB;
- **a search** over all the diagrams, by words, meaning or graph, with a reranker.

The whole page is handwritten: prose, formulas and diagrams are all by hand. So the hard
problem is not "is this a drawing?" but "**which ink is a diagram, and which is just text?**"
That is why the workflow finds the diagrams first and sets the prose aside before anything else.

## The workflow at a glance

```
 scan ──► 1 polish ──► 2 find the diagrams ──► 3 cut out the text ──► 4 shapes (cuts)
                                                                        │
   ┌────────────────────────────────────────────────────────────────────┘
   ▼
 5 lines of identity ──► 6 words and their meaning ──► 7 each diagram read by several VLMs
                                                                        │
   ┌────────────────────────────────────────────────────────────────────┘
   ▼
 8 consensus ──► 9 embeddings ──► 10 reranking ──► 11 search
```

**How the steps work together**

- **Agents on a blackboard:** each step is an *agent* (`drawing_identifier/agents/`). The agents
  never call each other. They read and write one shared blackboard (`AnalysisContext`), and each
  says what it needs (`requires`) and what it gives (`provides`).
- **Who runs them:** the orchestrator, in one of three ways:
  - the fixed workflow drawn in the **Workflow** tab;
  - the same graph run by **LangGraph**;
  - a **VLM planner** that chooses each next step, among the agents exposed as **LangChain tools**.
- **By hand:** in the web UI, the **Step by step** buttons run the steps one at a time, in any
  order, so you can find the best sequence empirically.
- **Seeing each step:** every step adds a cell to the **Steps notebook**, with what it did as
  bullet points and a picture of the page after it.

## 1. Polishing the page (`preprocess`)

Goal: one clean, upright working image and a reliable mask of the ink. It runs **once** per
analysis, because every later coordinate is measured on that image.

**Cleaning the page:** `ImagePolisher` (`vision/image_utils.py`) runs these steps in order:

1. **Crop the page** out of the dark scanner or microfilm frame.
2. **Resize** the page: at most 1800 px on the longer side, small scans enlarged.
3. **Flatten the background**: divide by an estimate of the paper, which removes stains,
   shading and darker edges.
4. **Binarise**: Otsu's threshold, limited to a range, with hysteresis so faint strokes attached
   to dark ones are kept.
5. **Invert negative scans** (light ink on a dark background).
6. **Remove printed ruled lines**, then join the pen strokes they cut again.

**Measuring the page:**

- **The pen:** its normal stroke width and the width of heavy strokes. Almost every later
  threshold is a multiple of the stroke width, so the method works at any scan resolution.
- **The orientation:** word blobs that stand upright instead of lying flat mean the page lies on
  its side. Telling 0° from 180°, or 90° from 270°, needs reading, so only then is a VLM shown the
  page both ways round and asked which is upright.

**What drives the strategy:** microfilm frames, stained and ruled paper, and pages rotated by 90°
are the usual cases in this collection. Every setting is in the `preprocess:` section of the
config, and also on the Workflow tab's preprocess node.

## 2. Finding the hand-drawn diagrams first (`triage`)

Before looking for shapes, the **page survey** (`vision/diagram_first.py`) decides where the
diagrams are. It looks for:

- **heavy bars**: solid, roughly horizontal strokes with blank paper on both sides. These are the
  lines of identity. A heavily written word is not solid, and an underline has letters next to it;
- **ovals drawn as one or two arcs**, which are the cuts, even when the pen did not close them;
- **closed loops** round words.

Each candidate takes in the words written on its line. The result is a list of **diagram
regions**, each with the reasons it counts. A VLM, when available, adds a survey of the page
(how much is prose, diagram, formula or drawing) and the kinds of diagram it sees.

## 3. Cutting out the text (`separate`)

The ink is split into two channels:

- **diagram channel**: the ink of the triage regions, plus a margin of about half a text line;
- **text channel**: everything else, set aside.

**From here on, the working image is the diagrams only, on white paper.** Every later step
(shapes, lines, VLMs, crops, pictures) sees no prose at all, so a word of the running text can no
longer be mistaken for a shape or a line.

The whole page is kept for the text views (**Text only**, prose blocks) and for the database. A
checkbox, or `separate.enabled: false`, switches this off for comparison.

## 4. Recognising the diagram as shapes (`shapes`, `diagrams`)

**Finding the shapes** (`shapes`): the detector finds closed outlines and fits a primitive to each
one: ellipse, circle, rectangle, rounded rectangle or polygon. It closes small pen gaps and scores
how well the outline fits. It can run:

- with classical CV;
- with an ensemble for hand-drawn ovals (`spiral`);
- with a trained YOLO model;
- with any combination of these.

The ovals found by triage are added as ellipses, so an oval drawn as two arcs is still a cut.

**Nesting** (`topology`): it computes what is inside what, so each shape gets a depth, a parent
and its children. In an existential graph, depth is logic: an odd depth is a negated area.

**Diagrams** (`diagrams`): it groups everything into separate diagrams and crops each one. The
crop always includes the lines and words that belong to the diagram, and two diagrams side by
side (*W.* / *E.*) are split. The **Diagrams** tab shows them as a gallery.

## 5. Lines of identity (`connections`)

- **Which lines:** lines are traced on the skeleton of the ink left once the outlines are
  erased. **Heavy** lines, found by stroke width, are lines of identity: each one stands for one
  individual, and its branches that join count as the same individual.
- **What counts as a line:** only a straight stroke or a single smooth arc. Hooks, S shapes and
  Z shapes are handwriting. A stroke that mostly follows an oval's outline belongs to the oval and
  is not a line.
- **Line ends:** each end is attached to what it touches: a shape, another line, or a word. When
  an end touches nothing, the word straight ahead of it is taken (in *man ― wounded*, the line
  ends at "man").

## 6. The text inside the diagram and its meaning (`text_layout`, `text_reader`, `eg`)

**Reading the words:**

- **Where the words are** (`text_layout`): only inside the diagram regions. The prose outside is
  located only when you ask for it.
- **What they say** (`text_reader`): the words are read with OCR (Tesseract, EasyOCR, TrOCR) or a
  VLM, or with the **consensus cascade**, which uses cheap local engines first and moves to
  stronger models only when the engines disagree.

**The meaning** (`eg`, `drawing_identifier/eg.py`): the cuts, the lines of identity and the words
are read as a **Peirce existential graph**:

- each word attached to lines is a predicate, and each line of identity is an existentially
  quantified variable;
- each cut is a negation, and nesting gives the scope.

The result is written in **EGIF**, for example `~[ [*x] (man x) ~[ (mortal x) ] ]`, and as a
**first-order logic formula**, for example `∀x (man(x) → mortal(x))`: every man is mortal.

## 7. Evaluation by several VLMs (`vlm_analyst`, `diagram_check`)

Each diagram is shown to the VLMs **one at a time**, cropped. In the Analyse tab you choose which
VLMs read the diagrams, and in which order.

**Local models:**

- Qwen2.5-VL (3B or 7B);
- SmolVLM;
- through Ollama or Transformers, on your GPU.

**Cloud models:** Claude, GPT and Gemini, and other providers through LangChain.

**What each VLM is asked:**

- **`vlm_analyst`:** draw what it sees (shapes, lines, words). The first VLM's reading is merged
  into the detections. The others are kept as second opinions.
- **`diagram_check`:** first describe everything visible in the diagram, then give its kind, the
  number of cuts, the words, its own EGIF and the meaning. Finally, judge the program's reading:
  what is right, what is missing, what is wrong.
- **`verifier`** (optional): checks the whole analysis and asks for steps to be re-run, for
  example "re-read T3" or "the corners of S2 are rounded", until it is satisfied or out of rounds.

In the **Diagrams** tab, each diagram card lists what each VLM saw as bullet points, and the
readings side by side.

## 8. Consensus between the VLMs and tools (`db/consensus.py`)

Every tool's answer is kept, never overwritten. The consensus is **recomputed** each time an
answer is added, so a new model or a correction can change it, and every decision can be audited.

**For a diagram:**

1. Each interpretation is reduced to a canonical key: its EGIF, with variable names and the order
   of items normalised so that equivalent graphs match. Without an EGIF, the outline of its shapes
   and words is used.
2. Keys are grouped by similarity. Answers from the same model family count once.
3. The heaviest group wins. The status is:
   - `consensus` when enough independent tools agree (`consensus.min_agree`, `consensus.agreement`);
   - `single` when only one tool answered;
   - `disputed` otherwise.
4. **A person's answer always wins**, with status `confirmed`.

**For a text zone:** the same weighted vote is used, on the readings.

## 9. Embeddings of the results (`search/records.py`, `search/embedders.py`)

The search works on **whole diagrams**, not on loose shapes. Each diagram of the database becomes
one **record** (`DiagramRecord`), built from:

- **its words**: the agreed reading of each of its text zones;
- **its agreed reading**: the consensus EGIF and its first-order formula;
- **what it means and what kind it is**: the meaning a person wrote with their own interpretation,
  and the meaning and kind each VLM gave when it checked the diagram (`diagram_check`);
- **how sure the tools are**: the consensus status (`confirmed`, `consensus`, `single`,
  `disputed`) and the agreement;
- **its structure**: the counts of cuts, words and lines, and the crop picture.

The record's text (words, meaning, kind, formula, graph) gets an **embedding**:

- **Semantic** (`SentenceEmbedder`): a sentence-transformers model, `all-MiniLM-L6-v2` by default.
  It runs locally, on the GPU when there is one. Texts with the same meaning lie close together,
  so "every human dies" finds the diagram that means "Every man is mortal".
- **Fallback** (`HashNgramEmbedder`): hashed character 3-grams, with no model and no download. It
  matches spellings, not meanings. It is used when sentence-transformers is not installed.

The embedder is chosen by `search.embedder` (`auto`, `hash` or a model id).

**Keeping the index up to date:** the index is refreshed from the database before every search.
Only diagrams that changed are embedded again: a new VLM interpretation, a correction, a new
consensus. Deleted diagrams are removed. The index is stored in `data/search/<embedder>/`.

The older `drawid index` / `drawid search` still index **single shapes** of one analysis, with
filters on their nesting (see step 11).

## 10. Reranking (`search/rerank.py`)

The vector index gives a rough candidate list: the `search.recall` nearest diagrams, 50 by
default. A **reranker** then scores each candidate again, reading the query and the diagram
together.

**The built-in reranker** (`HeuristicReranker`) mixes four signals, each between 0 and 1:

| Signal | What it measures |
|---|---|
| **vector** | the similarity the index gave |
| **words** | the share of the query's words the diagram really contains (its words, meaning, kind, formulas), allowing small spelling differences such as "mortals" for "mortal" |
| **logic** | when the query is a graph written in EGIF: how close it is to the diagram's agreed reading, both in canonical form. The same graph with other variable names, or its items in another order, matches exactly. |
| **trust** | a small tie-breaker: confirmed by a person > tools agree > one tool > tools disagree |

**The cross-encoder** (`CrossEncoderReranker`, when sentence-transformers is installed): a model
(`ms-marco-MiniLM-L-6-v2`) reads query and diagram text as one input, which is much finer than
comparing two separate vectors. Its score is blended with the built-in one, so the logic and trust
signals still count.

**After reranking:** hits under `search.min_score` (0.2) are dropped. Each hit keeps its signals,
so the UI can show **why** a diagram came first.

## 11. Search (Search tab, `drawid db search`)

**What you can type:**

- **words**: `mortal man`;
- **a sentence**: `every human dies`. This is search by meaning, with the semantic embedder;
- **a graph in EGIF**: `~[ [*a] (man a) ~[ (mortal a) ] ]`, which finds the same graph whatever
  its variable names;
- **nothing**: lists the diagrams that pass the filters, the most trusted first.

**Filters:**

- **consensus status**, e.g. only `confirmed` and `consensus`, or every `disputed` diagram to review;
- **kind of diagram**, e.g. `existential`, `flowchart`;
- **at least N cuts** in the agreed reading;
- **one file**, from the command line.

**Where to search:**

- **The Search tab** shows a gallery of the diagram crops, best first. Under it, a list gives for
  each diagram its page, words, graph, formula, meaning, status and the signals that put it there.
- **The command line:** `drawid db search "every man is mortal" --status confirmed --min-cuts 2`,
  and `drawid db index` to only refresh the index.

**Shape search:** `drawid search` still searches single shapes by words and structure, for example
`--type ellipse --min-depth 2` for cuts nested at least two deep, or `--corrected`.

## Checking the results

- **Test cases** (Test cases tab, `testcases/`): you mark the diagrams of a page yourself. Each
  diagram opens upright in an element editor: you correct the expected ovals and lines in the
  list beside the pad (kind, move, size, delete, add) or by hand on the pad (red: heavy line,
  blue: thin line, green: oval), and write the expected words. Every run compares the app with your marks, with a margin of error.
  The test suite runs every kept case, so a change that breaks one of your pages fails.
- **Benchmark tab:** compares detectors, OCR engines and VLMs on synthetic and real pages.

## Where things are

| Part | Code |
|---|---|
| Polishing, orientation | `vision/image_utils.py`, `vision/preprocess.py`, `agents/perception.py` (`PreprocessAgent`) |
| Finding the diagrams first | `vision/diagram_first.py` (`TriageAgent`) |
| Cutting out the text | `SeparateAgent` in `agents/perception.py` |
| Shapes, nesting, diagram crops | `vision/shapes.py`, `vision/topology.py`, `vision/diagrams.py` |
| Lines of identity | `vision/lines.py` (`ConnectionAgent`) |
| Words and their meaning | `agents/perception.py` (`TextLayoutAgent`), `agents/reasoning.py` (`TextReaderAgent`), `eg.py` |
| VLM readings and checks | `agents/reasoning.py` (`VLMAnalystAgent`, `VerifierAgent`), `agents/check.py` (`DiagramCheckAgent`) |
| Consensus and database | `db/consensus.py`, `db/repository.py`, `db/store.py` (local SQLite, Cosmos DB) |
| Embeddings, reranking, search | `search/` (`records.py`, `embedders.py`, `rerank.py`, `engine.py`), `ui_search.py`, `drawid db search`; shape search in `index.py` |
| Running the agents | `agents/orchestrator.py`, `agents/lc_tools.py` (LangChain tools), `agents/planner.py`, `agents/lc_graph.py` (LangGraph) |
| Web UI | `ui.py` (Analyse), `ui_stepwise.py` (Step by step), `ui_workflow.py`, `ui_database.py`, `ui_search.py`, `ui_testcases.py`, `ui_diagram_view.py` and `ui_diagram_case.py` (a picked diagram, its segments and its test case form), `ui_element_editor.py` (test case element editor; logic in `testcases/editor.py`) |

## What could come next

1. **Embedding the picture** of each diagram (a CLIP-style or VLM embedding of the crop), to find
   diagrams that *look* alike even when their words were not read.
2. **A VLM judge** as a last reranking stage, for the top few candidates.
3. **Searching by formula:** today a first-order formula in the query is matched as text; parsing
   it into a graph would let `∀x (man(x) → mortal(x))` match the EGIF exactly.
4. **Qdrant or Azure AI Search** for the diagram index, next to Cosmos DB, when the collection is large.
