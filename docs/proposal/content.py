"""The proposal's text, section by section (HTML fragments). Status labels: avail / ext / opt."""

import figures as fig

AV = '<span class="tag av">Available</span>'
EX = '<span class="tag ex">Extension</span>'
OP = '<span class="tag op">Optional</span>'


def table(head, rows, cls="", widths=None):
    """An HTML table with a header row; widths fixes the column widths."""
    cols = "".join(f'<col style="width:{w}">' for w in widths) if widths else ""
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><colgroup>{cols}</colgroup><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def figure(svg, n, caption):
    """A numbered figure with its caption."""
    return f'<figure>{svg}<figcaption><b>Figure {n}.</b> {caption}</figcaption></figure>'


SECTIONS = []


def section(num, title, html, *, new_page=True):
    """Add a section to the document; new_page starts it on a new page, otherwise it follows the previous one."""
    SECTIONS.append((num, title, html, new_page))


# ============================================================================ 1
section("1", "Executive summary", f"""
<p class="lead">The client holds collections of scanned, entirely handwritten pages in which prose, formulas and
hand-drawn diagrams are mixed together, above all Charles S. Peirce's <b>existential graphs</b>: ovals (<i>cuts</i>),
heavy lines (<i>lines of identity</i>) and the words written inside and around them. Reading these diagrams by hand is
slow and inconsistent; reading them with a single AI model is not reliable enough to be trusted.</p>

<p>We propose a platform that <b>takes a set of images</b> and, for every page:</p>
<ol>
<li>finds the hand-drawn diagrams <b>first</b> and cuts each one out as <b>its own picture</b>, without the prose around it and without ever cutting one of its lines;</li>
<li>recognises each diagram's structure (cuts, nesting, lines of identity, words) and turns it into <b>logic</b>: EGIF and first-order logic;</li>
<li>has every diagram <b>read and checked by several vision-language models (VLMs)</b> and OCR engines, and keeps one <b>agreed, auditable reading</b>, with a person's correction always winning;</li>
<li>stores everything in a database shaped for <b>Azure Cosmos DB</b>, where it can be <b>searched and queried</b>, per diagram and per whole page.</li>
</ol>

<p>The proposal builds on a <b>working prototype</b>: the eleven processing steps, a multi-agent orchestration with
three modes, the consensus engine, the database, semantic search and a web application already run end to end and are
covered by 271 automated tests. What the client is asked to validate is therefore less "can it be done" than
<b>how far to take it</b>:</p>

<div class="cards">
 <div class="card"><div class="k">A</div><b>Workflow and outputs</b><br>the eleven steps of section 4, their outputs and the success criteria of section 2.3.</div>
 <div class="card"><div class="k">B</div><b>Microservices</b> {OP}<br>one dedicated service per step, coordinated by an orchestrator (section 5.2).</div>
 <div class="card"><div class="k">C</div><b>Multi-agent extensions</b> {EX}<br>conversational memory, agent-to-agent messages and a query agent over the results (section 6).</div>
 <div class="card"><div class="k">D</div><b>VLM consensus strategy</b><br>which models, for which use case, and when to escalate to cloud models (section 7).</div>
</div>

<div class="figs">
 <div><b>11</b><span>processing steps</span></div>
 <div><b>14</b><span>agents</span></div>
 <div><b>3</b><span>orchestration modes</span></div>
 <div><b>12+</b><span>VLM profiles, plus any LangChain model</span></div>
 <div><b>6</b><span>tiers in the reading cascade</span></div>
 <div><b>271</b><span>automated tests passing</span></div>
</div>

<div class="note"><b>How to read this document.</b> Every capability carries a status label:
{AV} works in the current code and can be demonstrated; {EX} is proposed and builds on the existing code;
{OP} is offered on request and is decided by the client (section 13). The decisions requested are collected in
section 13, and the validation form is in section 14.</div>
""")

# ============================================================================ 2
section("2", "Context and objectives", f"""
<h3 id="s2-1">2.1 Context</h3>
<p>The pages come from handwritten notebooks and manuscripts, often scanned from microfilm at low resolution, sometimes
turned by 90°, stained, or written on ruled paper. <b>Everything on the page is handwritten</b>: the prose, the
formulas and the diagrams. The hard problem is therefore not "is this a drawing?" but <b>"which ink is a diagram and
which is text?"</b>, which is why the workflow finds the diagrams before anything else and sets the prose aside.</p>
<p>In an existential graph the drawing <i>is</i> the logic: a cut is a negation and nesting gives its scope; a line of
identity is an individual (an existentially quantified variable); a word attached to a line is a predicate. Reading a
diagram correctly means recovering these elements and their relations exactly, not just transcribing words.</p>

<h3 id="s2-2">2.2 Objectives</h3>
{table(["#", "Objective"], [
    ["O1", "Process a <b>set of images</b> unattended (files or folders), with one result per page and per diagram."],
    ["O2", "Find every hand-drawn diagram and cut it out <b>whole</b>: its lines and frames never cut, the surrounding prose left out."],
    ["O3", "Recover each diagram's <b>structure</b> (cuts, nesting, lines of identity, words) and its <b>meaning</b> (EGIF and first-order logic)."],
    ["O4", "Obtain <b>several independent readings</b> (VLMs and OCR) and one <b>agreed, auditable</b> reading per diagram and per word; a person's correction always wins."],
    ["O5", "Store everything in a database ready for <b>Azure Cosmos DB</b>, and make it <b>searchable and queryable</b>, per diagram and per whole page."],
    ["O6", "Make quality <b>measurable</b>: diagrams marked by a person, benchmarks and regression tests."],
], widths=["8%", "92%"])}

<h3 id="s2-3">2.3 Success criteria (proposed, to be agreed)</h3>
<p>The figures below are our proposal. They are measured on a <b>reference set of the client's own pages</b>, marked in
the application's test-case editor (section 9), and are to be confirmed or changed by the client.</p>
{table(["Criterion", "How it is measured", "Proposed target"], [
    ["Diagrams found", "share of the marked diagrams found (box overlap IoU ≥ 0.5)", "≥ 90 %"],
    ["No false diagrams", "share of the diagrams found that a person also marked", "≥ 85 %"],
    ["Cuts and lines of identity", "marked ovals and heavy lines matched within the tolerance", "≥ 85 %"],
    ["Words inside diagrams", "agreed readings equal to the marked words", "≥ 80 % before review"],
    ["Meaning", "agreed EGIF equivalent to the marked EGIF", "≥ 70 % before review"],
    ["Throughput", "pages per hour on the agreed hardware, VLM checks included", "to be set after phase 1"],
], widths=["24%", "52%", "24%"])}
""")

# ============================================================================ 3
section("3", "Scope", f"""
<h3 id="s3-1">3.1 Inputs</h3>
<ul>
<li>A <b>set of images</b>: single files or whole folders, in JPG, PNG, TIFF, WebP or BMP. Each image is one page (a double-page spread is also handled).</li>
<li>Optional settings per run: the workflow, the VLMs per step, whether cloud models may be used, and whether the prose outside the diagrams is to be read too.</li>
</ul>

<h3 id="s3-2">3.2 Outputs</h3>
{table(["Level", "What is produced", "Status"], [
    ["Per page", "the structured result (JSON); the page with every detection drawn; the clean working image; the page with only the diagrams; the text-only view; a step-by-step notebook of the run; Markdown, DOT and Mermaid exports", AV],
    ["Per diagram", "its own picture (D1, D2…); its shapes, nesting, lines of identity and words; its EGIF and first-order formula; every VLM reading and check; the agreed reading and its status", AV],
    ["Per collection", "a database of files, diagrams and text zones with every tool's answer and the consensus; a search index; reports of the test cases", AV],
    ["Per batch", "a run report (pages done, failed, to review) and resumable jobs", EX],
], widths=["17%", "68%", "15%"])}

<h3 id="s3-3">3.3 Out of scope (unless requested)</h3>
<ul>
<li>A full transcription of the prose: it is located and kept, and read only on request.</li>
<li>A logical reading of other notations: flowcharts, trees and tables are detected and kept as diagrams, but only existential graphs are turned into logic.</li>
<li>Training models on the client's data: the tools exist in the code (section 6.6); a training campaign is a separate decision.</li>
<li>Hosting and operation of a production platform: covered only by the optional microservice phase (section 10).</li>
</ul>
""")

# ============================================================================ 4
steps = [
    ["1", "<b>Polish the scan</b><br><span class='m'>preprocess</span>", "Crops the scanner frame, resizes, flattens stains and shading, binarises, inverts negatives, removes printed rules; measures the pen; turns the page upright (a VLM is asked only when the orientation is unsure).", "OpenCV, Otsu threshold with hysteresis", AV],
    ["2", "<b>Find the diagrams first</b><br><span class='m'>triage</span>", "Finds heavy bars (lines of identity), ovals drawn as one or two arcs even with gaps, and closed loops, each with the words on its line. A VLM, when available, adds a survey of the page.", "skeleton and arc analysis", AV],
    ["3", "<b>Cut out the text</b><br><span class='m'>separate</span>", "Splits the ink into a diagram channel and a text channel, then cuts <b>one picture per diagram</b>: only its own ink, on white paper, its lines never cut.", "connected-component ownership", AV],
    ["4", "<b>Shapes and nesting</b><br><span class='m'>shapes, topology</span>", "Fits ellipses, circles, boxes and polygons to closed outlines; computes what is inside what (depth = negation).", "CV, oval ensemble, YOLO-seg (trainable)", AV],
    ["5", "<b>Lines of identity</b><br><span class='m'>connections</span>", "Traces lines on the skeleton once outlines are erased; heavy lines by stroke width; each end attached to the word or shape it touches.", "skeleton tracing", AV],
    ["6", "<b>Words and meaning</b><br><span class='m'>text_layout, text_reader, eg</span>", "Locates the words inside the diagram, reads them (OCR, VLM or the consensus cascade) and reads the diagram as an existential graph.", "Tesseract, EasyOCR, TrOCR, VLMs", AV],
    ["7", "<b>Several VLMs</b><br><span class='m'>vlm_analyst, diagram_check, verifier</span>", "Each diagram picture is read by the chosen VLMs and checked by every available VLM, which also judges the program's reading.", "local and cloud VLMs", AV],
    ["8", "<b>Consensus</b>", "One agreed reading per diagram and per word, recomputed whenever an answer is added; a person's answer always wins.", "canonical-EGIF weighted vote", AV],
    ["9", "<b>Embeddings</b>", "Each diagram becomes one record (words, meaning, kind, formula, structure) with a semantic vector.", "sentence-transformers or hashed n-grams", AV],
    ["10", "<b>Reranking</b>", "Candidates are scored again on vector similarity, words, logic (EGIF match) and trust (consensus status).", "heuristic + cross-encoder", AV],
    ["11", "<b>Search and query</b>", "Search by words, by a sentence (meaning) or by a graph in EGIF, with filters (available); questions in natural language to a query agent (extension, section 6.5).", "Search tab, CLI; query agent", f"{AV}<br>{EX}"],
]
section("4", "The processing workflow", f"""
<p>The workflow is the sequence of steps the client declared. Each step is carried by one or more agents (section 6)
and can be configured, reordered in the workflow editor, or run by hand one step at a time.</p>
{figure(fig.workflow(), 1, "The workflow, from a set of images to search. Steps 1–3 run once per page; steps 4–7 run on each diagram picture on its own, in parallel; steps 8–11 work on the whole collection.")}

<h3 id="s4-1">4.1 The steps</h3>
{table(["#", "Step", "What it does", "Main techniques", "Status"], steps, cls="small", widths=["4%", "18%", "48%", "18%", "12%"])}

<h3 id="s4-2">4.2 Processing a set of images</h3>
<ul>
<li><b>Batch intake</b> {AV}: a list of files or folders is analysed in one command (<span class="m">drawid analyze folder/</span>) or from the web application. Every page is independent, so pages can run in parallel.</li>
<li><b>Three levels</b>: steps 1–3 once per page; steps 4–7 on each diagram picture separately, so a diagram never influences its neighbour; steps 8–11 on the collection, updated incrementally as pages arrive.</li>
<li><b>Results</b> {AV}: saved per page and per diagram, and written to the database, where the consensus is recomputed and the search index refreshed for the changed diagrams only.</li>
<li><b>Batch jobs</b> {EX}: a job manifest (images, settings, priority), resumable runs after an interruption, a progress and error report per batch, and a review queue of the pages and diagrams that need a person.</li>
</ul>

<h3 id="s4-3">4.3 Configurability and transparency</h3>
<ul>
<li>Every threshold is a setting (YAML configuration), shown on each step in the <b>Workflow</b> tab, where the graph of steps can also be edited.</li>
<li>The <b>Step by step</b> mode lets an operator run the steps in any order, to find the best sequence empirically.</li>
<li>The <b>Steps notebook</b> shows, after every step, what it did as bullet points and a picture of the page or of each diagram; a run can be stopped at any time.</li>
</ul>
""")

# ============================================================================ 5
services = [
    ["Orchestrator", "the workflow graph, the run state, scheduling, fan-out per diagram, retries, timeouts, pauses for a person", "small, highly available"],
    ["preprocess · triage · separate", "steps 1–3 on one page", "CPU, horizontal"],
    ["shapes · lines · text & OCR", "steps 4–6 on one diagram picture", "CPU; GPU for YOLO and OCR models"],
    ["EG interpreter", "step 6: existential graph to EGIF and logic", "CPU, light"],
    ["VLM gateway", "step 7 and every VLM call: routing local / cloud, quotas, cost accounting, caching, model registry", "GPU pool + cloud APIs"],
    ["consensus", "step 8, owns the agreed readings", "CPU"],
    ["indexer · search & rerank", "steps 9–11", "CPU; GPU for embeddings at volume"],
    ["query agent", "conversational questions over the results (section 6.5)", "CPU + a VLM/LLM via the gateway"],
    ["API gateway & web UI", "uploads, results, review, search, authentication", "web"],
]
section("5", "Solution architecture", f"""
<h3 id="s5-1">5.1 Today: a modular application {AV}</h3>
<p>The prototype is one Python application organised in clear layers: the vision library; the agents and their shared
blackboard; the orchestrator; a VLM layer with one backend per provider; the transcription engines; the database
layer (local SQLite or Azure Cosmos DB); the search stack; the web application (Gradio with React components) and a
command line. Each step already has a strict contract: <b>what it needs</b>, <b>what it gives</b>, <b>what it makes
stale</b>, and a <b>report</b> of what it did. This contract is what makes the microservice option below a mechanical
change rather than a rewrite.</p>

<h3 id="s5-2">5.2 Option: one microservice per step, with an orchestrator {OP}</h3>
{figure(fig.architecture(), 2, "Target architecture of the optional phase: each declared step is a dedicated service; the orchestrator is the only component that knows the workflow and coordinates the services through commands and events.")}
<p><b>Design principles</b></p>
<ul>
<li><b>One service per step</b>, stateless, with one contract: it receives a job id, references to its inputs (images and pictures in blob storage) and its settings; it returns references to its outputs and a step report (summary, figures, timings). This mirrors the agents' contract of today.</li>
<li><b>The orchestrator coordinates; services never call each other.</b> It derives the order from what each step needs and gives, keeps the run state (today's blackboard becomes a persistent run document), fans steps 4–7 out per diagram picture, retries with back-off, enforces timeouts and idempotency, re-runs the steps a change made stale, and pauses a run for a person's decision.</li>
<li><b>Asynchronous by default</b>: commands and events on a message bus for long work; synchronous calls only for short lookups. Images travel by reference, never inside messages.</li>
<li><b>One VLM gateway</b> in front of every model: local GPU pool or cloud API, quotas, cost per run, caching of identical requests, and a registry of the models allowed for each use case.</li>
<li><b>Each service owns its data</b>: the consensus service the agreed readings, the search service the index.</li>
<li><b>Observability</b>: a trace per run and per step (OpenTelemetry), metrics and logs; the Steps notebook becomes the run's timeline.</li>
</ul>
{table(["Service", "Responsibility", "Scaling and hardware"], services, cls="small", widths=["24%", "52%", "24%"])}

<p><b>Proposed deployment on Azure</b> (to be confirmed with the client's IT): Azure Container Apps or AKS with a GPU
node pool for the local models; Azure Service Bus; Blob Storage; Cosmos DB; Azure AI Search for the vector index at
volume; Key Vault for API keys; Entra ID for authentication.</p>

<h3 id="s5-3">5.3 Trade-offs and recommendation</h3>
{table(["", "Modular application (today)", "Microservice per step"], [
    ["Deployment", "one package, simple", "one image per service, needs a platform"],
    ["Scaling", "the whole application at once", "each step on its own (GPU only where needed)"],
    ["Fault isolation", "a crash stops the run", "a failing step is retried alone"],
    ["Team independence", "one code base", "services released separately"],
    ["Overhead", "in-process calls, lowest latency", "network hops and serialisation per step"],
    ["Operating effort", "low", "higher: platform, monitoring, security"],
], widths=["22%", "39%", "39%"])}
<div class="note"><b>Our recommendation.</b> Keep the modular application for the validation and tuning phases, then
move to services <b>in two stages</b>: first the parts that need their own hardware and scale differently (the VLM
gateway, OCR and the orchestrator), then the remaining vision steps only if the volumes require it. Because every
step already has its own contract, each can be wrapped as a service without touching its algorithm.</div>
""")

# ============================================================================ 6
agent_rows = [
    ["preprocess", "polish the scan, turn it upright", "image → working page", "when unsure"],
    ["triage", "find the hand-drawn diagrams first", "working page → regions", "page survey"],
    ["separate", "cut out the text; one picture per diagram", "regions → diagram pictures", "–"],
    ["shapes", "closed outlines and their kind", "pictures → shapes", "–"],
    ["connections", "lines and lines of identity", "shapes → lines", "–"],
    ["text_layout", "where the words are", "lines → text regions", "–"],
    ["topology", "nesting, what touches what", "shapes → relations", "–"],
    ["diagrams", "the list of diagrams and their elements", "relations → diagrams", "–"],
    ["eg", "existential graph → EGIF, logic", "relations → meaning", "–"],
    ["text_blocks", "the prose-only parts of the page", "relations → text blocks", "–"],
    ["vlm_analyst", "each diagram drawn by a VLM", "text regions → readings", "yes"],
    ["text_reader", "read the words (OCR, VLM, cascade)", "text regions → words", "yes"],
    ["verifier", "critique and re-run requests", "relations → corrections", "yes"],
    ["diagram_check", "every VLM checks each diagram", "relations → checks", "yes"],
]
section("6", "The multi-agent framework", f"""
<p>Every step is carried by an <b>agent</b>. The framework decides which agent runs when, lets agents exchange
information without depending on each other, remembers what matters, and answers questions on what was extracted.</p>
{figure(fig.agents(), 3, "The multi-agent framework. Solid borders are available today; dashed borders are the proposed extensions.")}

<h3 id="s6-1">6.1 The agents {AV}</h3>
{table(["Agent", "Role", "Needs → gives", "Uses a VLM"], agent_rows, cls="small", widths=["17%", "43%", "28%", "12%"])}

<h3 id="s6-2">6.2 Coordination and orchestration {AV}</h3>
<ul>
<li><b>A shared blackboard.</b> The agents never call each other: they read and write one shared state of the run, and each declares what it needs, what it gives and what it makes stale. The orchestrator re-runs stale steps automatically.</li>
<li><b>Three orchestration modes</b>: a <b>fixed workflow</b> (the graph drawn in the Workflow tab); the same graph run as a <b>LangGraph</b> state machine; or a <b>VLM planner</b> that chooses the next agent among the agents exposed as <b>LangChain tools</b>, within a step budget.</li>
<li><b>A person in the loop</b>: the step-by-step mode, live progress after every step, and a Stop button.</li>
</ul>

<h3 id="s6-3">6.3 Agent-to-agent communication</h3>
<p><b>Today</b> {AV}: agents communicate <b>through the blackboard</b>. The verifier's critique becomes re-run requests
("re-read T3", "the corners of S2 are rounded") that the orchestrator or the planner executes; the diagram check
compares the readings of every VLM with the program's own.</p>
<p><b>Proposed</b> {EX}: explicit <b>agent-to-agent messages</b>, always mediated by the orchestrator so that every
exchange is logged and bounded.</p>
{table(["Field", "Meaning"], [
    ["from / to", "the sending agent and the agent (or role) addressed"],
    ["intent", "request · inform · critique · propose · accept · reject"],
    ["subject", "the diagram, element or page concerned (ids)"],
    ["payload and evidence", "the content, and references to the pictures and readings it relies on"],
    ["correlation id, deadline", "to follow a conversation and stop it in time"],
], cls="small", widths=["26%", "74%"])}
<p>Patterns enabled: a <b>critic–actor loop</b> (verifier ↔ shapes or lines), a <b>debate</b> between VLMs on a
disputed diagram (each sees the others' readings and may revise, for a limited number of rounds), and
<b>delegation</b> (the query agent asks the search or logic agents). Guardrails: a round limit, a cost budget per run,
and no agent may change an answer a person confirmed. The format can follow an open agent-to-agent protocol if the
client wants interoperability with other agent systems.</p>

<h3 id="s6-4">6.4 Conversational memory {EX}</h3>
{table(["Memory", "What it holds", "Lifetime", "Status"], [
    ["Working", "the blackboard of one run: pictures, graph, reports, requests", "one run", AV],
    ["Conversation", "the dialogue of one user with the query agent; summarised when long", "a user thread (checkpoints)", EX],
    ["Long-term", "corrections, confirmed readings, the author's vocabulary and abbreviations, user preferences", "the collection", EX],
    ["Episodic", "past runs and their traces: which settings worked for which kind of page", "the collection", EX],
], cls="small", widths=["16%", "50%", "20%", "14%"])}
<p>Memory is stored with the data (Cosmos DB), isolated per user and per collection, retrieved by relevance, and
subject to a retention policy chosen by the client (decision D5); a user can ask for their conversations to be
deleted.</p>

<h3 id="s6-5">6.5 Retrieving and querying the extracted information</h3>
<p>The information is kept at four levels: <b>element</b> (a shape, a line, a word), <b>diagram</b>, <b>page</b>
(the whole image: its diagrams, its prose blocks, its layout) and <b>collection</b>.</p>
<p><b>Available today</b> {AV}: the database of files, diagrams and text zones with every tool's answer and the
consensus; <b>diagram search</b> by words, by meaning (semantic embeddings) or by a graph in EGIF, with filters on
consensus status, kind of diagram and number of cuts, reranked on words, logic and trust; <b>shape search</b> with
structure filters (e.g. ovals nested at least two deep); the Database tab to review and correct.</p>
<p><b>Proposed</b> {EX}: a <b>query agent</b> that answers questions in natural language, grounded only on the stored
results (retrieval-augmented), citing the diagrams and pages it used and showing their pictures. Its tools:
<span class="m">search_diagrams</span>, <span class="m">get_diagram</span>, <span class="m">get_page</span>,
<span class="m">compare_readings</span>, <span class="m">explain_consensus</span>, <span class="m">find_similar</span>,
<span class="m">re_run_step</span>. Examples:</p>
<ul class="q">
<li>"Which diagrams on page 12 contain a double cut?"</li>
<li>"Show me the diagrams that mean <i>every man is mortal</i>."</li>
<li>"Where do the models disagree on page 3, and why?"</li>
<li>"On the whole image: what does the prose say about diagram D2?"</li>
</ul>

<h3 id="s6-6">6.6 Other use cases already in the code {AV}</h3>
{table(["Use case", "What it gives the client"], [
    ["Test cases marked by a person", "a person marks the diagrams of a page (ovals, lines, words, EGIF) in a drawing editor; every run is compared with the marks, with a margin of error; the automated tests run every kept case"],
    ["Benchmarks", "detectors, OCR engines and VLMs compared on the same synthetic or real pages, and every engine compared on one selected segment"],
    ["Review and corrections", "corrections in the Database tab always win the consensus and are kept as training data"],
    ["Synthetic data and training", "a generator of hand-drawn pages; training of the YOLO detector, LoRA fine-tuning of a local VLM, fine-tuning of Tesseract, TrOCR and SmolVLM for the handwriting"],
    ["Workflow and agent editors", "the workflow graph, each step's tools and settings, and each agent's model and prompt, edited from the web application"],
    ["Views", "Detections, Text only, Diagrams (gallery, segments with their values), Drawings only, Steps notebook"],
    ["Exports", "JSON, Markdown, DOT, Mermaid; COCO datasets; push of the database to Cosmos DB"],
    ["Coding-agent add-on", "a separate, sandboxed coding agent that tunes settings and reports figures, without touching the application"],
], cls="small", widths=["28%", "72%"])}
""")

# ============================================================================ 7
section("7", "VLM consensus", f"""
<p>No single model is trusted on its own. Several models answer, their answers are compared, and the agreement is
recorded with its evidence. The strategy differs by use case: some questions need one quick opinion, others an
independent vote.</p>

<h3 id="s7-1">7.1 The models {AV}</h3>
<ul>
<li><b>Local</b>, on the client's GPU: Qwen2.5-VL (3B and 7B), SmolVLM, Llama 3.2 Vision, through Ollama, vLLM or Hugging Face Transformers, and a locally fine-tuned model.</li>
<li><b>Cloud</b>: Anthropic Claude, OpenAI GPT, Google Gemini, and any chat model available through LangChain (for example Amazon Bedrock or Mistral).</li>
<li><b>Selection</b>: <i>auto</i> uses every available model in a preference order; a model can be set per agent, and the diagram readers are an ordered list. Only one local model uses the GPU at a time.</li>
</ul>

<h3 id="s7-2">7.2 Use cases and strategies</h3>
{table(["Use case", "Who answers", "Strategy", "Decision rule", "Status"], [
    ["Page orientation (0° or 180°)", "one VLM", "asked only when the geometry is unsure", "the VLM's answer is applied", AV],
    ["Page survey", "one VLM", "advisory", "refines the mix of prose and diagrams; never removes a diagram found by the geometry", AV],
    ["Reading the words", "OCR engines and VLMs", "tiered cascade: local first, escalate only on disagreement", "weighted vote; similarity ≥ 0.85; ≥ 2 engines and ≥ 60 % of the weight", AV],
    ["Reading a diagram", "an ordered list of VLMs", "primary reader and second opinions", "the first reading is merged into the detections; the others are kept for the vote", AV],
    ["Checking a diagram", "every available VLM", "independent review of the program's reading, diagram by diagram", "vote on the canonical EGIF (7.3)", AV],
    ["Verification loop", "one VLM as critic", "critique, then re-run requests", "at most 2 rounds", AV],
    ["Search ranking", "the consensus status", "trust signal", "confirmed > consensus > single > disputed", AV],
    ["Disputed diagrams", "VLMs, then a person", "a debate round, then a review queue", "a person confirms", EX],
], cls="small", widths=["17%", "15%", "24%", "32%", "12%"])}

{figure(fig.consensus(), 4, "How the consensus is reached: the tiered cascade for words (left) and the vote on the meaning of a diagram (right).")}

<h3 id="s7-3">7.3 How the agreement is computed {AV}</h3>
<ol>
<li><b>Every answer is kept</b>, never overwritten: the program's reading, each VLM's reading and check, each OCR engine's word, each person's correction.</li>
<li>For a diagram, each answer is reduced to a <b>canonical key</b>: its EGIF with variable names and item order normalised, so that equivalent graphs match (without an EGIF, the outline of its shapes and words is used).</li>
<li>Answers from the <b>same model family</b> count once; similar keys are <b>clustered</b>; the <b>heaviest cluster wins</b>.</li>
<li>The status is <b>consensus</b> when enough independent tools agree with enough of the weight, <b>single</b> when only one tool answered, <b>disputed</b> otherwise. A person's answer weighs 3, always wins and makes the status <b>confirmed</b>.</li>
<li>The agreement is <b>recomputed</b> whenever an answer is added, and the clusters, tools and weights are stored, so every decision can be audited.</li>
</ol>

<h3 id="s7-4">7.4 Cost, latency and privacy controls</h3>
<ul>
<li><b>Local first</b>: the cascade calls cloud tiers only when the local engines disagree; <span class="m">allow_remote = false</span> keeps every image on site.</li>
<li><b>Budgets</b>: at most 12 diagrams per page are checked by each VLM (largest first), one call per diagram per model; a cost budget per run and a cache of identical requests are proposed {EX}.</li>
<li><b>One GPU model at a time</b>, so a 12 GB card can run the local models in turn.</li>
</ul>

<h3 id="s7-5">7.5 Proposed improvements {EX}</h3>
<ul>
<li><b>Calibrated weights</b>: each model's weight per use case learnt from its accuracy on the client's test cases, instead of equal weights.</li>
<li><b>Abstention</b>: a model may answer "unsure", which counts neither for nor against.</li>
<li><b>Debate on disputed diagrams</b>, then a <b>review queue</b>: what stays disputed goes to a person, and the person's answer becomes training data (active learning).</li>
<li><b>A routing table</b> per use case (which models, in which order), kept up to date from the benchmark results.</li>
</ul>
""")

# ============================================================================ 8
section("8", "Data and storage", f"""
{table(["Document", "Holds", "Status"], [
    ["file", "the page (picture, rotation, crop, scale), the analysis summary", AV],
    ["diagram", "its box on the working page and on the original scan, its own picture, every interpretation (program, VLMs, people), the consensus", AV],
    ["textZone", "its box, every reading (engines, VLMs, people), the consensus, the diagram it belongs to", AV],
    ["conversation, memory", "threads of the query agent, long-term and episodic memory (section 6.4)", EX],
    ["run, job", "the persistent run state and the batch jobs (sections 4.2 and 5.2)", f"{EX} / {OP}"],
], widths=["20%", "66%", "14%"])}
<ul>
<li>Documents are shaped for <b>Azure Cosmos DB</b> (partition key <span class="m">/fileId</span>); a local SQLite store is used by default, and the database is pushed to Cosmos DB once its credentials are set in the environment.</li>
<li>Pictures are kept in a blob store and referenced from the documents; the search index is kept per embedding model.</li>
<li><b>Privacy</b>: images and texts stay local unless cloud models are allowed; API keys are never stored in files.</li>
</ul>
""", new_page=False)

# ============================================================================ 9
section("9", "Quality assurance and acceptance", """
<ul>
<li><b>Reference set</b>: the client provides a representative set of pages (size to be agreed, decision D8). Their diagrams are marked in the application's test-case editor: ovals, lines, words and EGIF, by the client or by us for the client to validate.</li>
<li><b>Measured on every run</b>: each run is compared with the marks, with a margin of error for hand-drawn shapes; the result per diagram is found, similar, merged, missed or extra, with precision, recall and overlap.</li>
<li><b>Regression safety</b>: the automated test suite (271 tests today) runs every kept test case, so a change that breaks one of the client's pages fails before it is delivered.</li>
<li><b>Acceptance</b>: at the end of each phase, the success criteria of section 2.3 are measured on the reference set and reported; the client accepts the phase or asks for corrections.</li>
</ul>
""", new_page=False)

# ============================================================================ 10
section("10", "Delivery plan", f"""
<p>The work is organised in phases, each closed by an acceptance gate. Durations and costs are estimated once the
scope is validated (section 13) and the reference set is known.</p>
{table(["Phase", "Content", "Deliverables", "Acceptance gate"], [
    ["0 · Validation", "review of this proposal, decisions D1–D8", "signed proposal", "section 14 signed"],
    ["1 · Baseline on the client's pages", "reference set marked; settings tuned per collection; batch jobs, run reports and review queue", "metrics report; batch processing of the collection", "criteria 2.3 measured"],
    ["2 · Multi-agent extensions", "conversational memory; agent-to-agent messages; query agent with its tools", "demonstration; tests of the agent conversations", "agreed question set answered with citations"],
    ["3 · Consensus calibration", "weights per model and use case; abstention; debate on disputed diagrams; routing table", "consensus report: agreement, cost, latency per model", "fewer disputed diagrams at equal or lower cost"],
    ["4 · Microservices " + OP, "services per step, orchestrator, VLM gateway, Azure deployment as code, observability", "deployed environment; load test", "throughput target met; failover tested"],
    ["5 · Handover", "documentation, training of operators and reviewers, support period", "manuals, training session", "client sign-off"],
], cls="small", widths=["18%", "34%", "26%", "22%"])}
""", new_page=True)

# ============================================================================ 11
section("11", "Risks and mitigations", table(["Risk", "Impact", "Mitigation"], [
    ["Very low-resolution or damaged scans", "diagrams missed or merged", "triage tuned on the reference set; test cases per collection; review queue"],
    ["A VLM invents what is not there", "wrong readings", "never a single source; vote between independent models; a person's answer wins"],
    ["Cloud cost or latency", "budget overrun, slow runs", "local models first; escalation only on disagreement; budgets per run"],
    ["Confidentiality of the manuscripts", "data leaves the site", "cloud models can be switched off; local models; the client's own Azure tenant"],
    ["GPU availability", "slow VLM steps", "one model at a time; queueing; optional cloud fallback"],
    ["Complexity of microservices", "delays, operating effort", "phased migration, existing step contracts, start with the GPU-heavy parts"],
    ["Notations other than existential graphs", "meaning not read", "still detected and stored as diagrams, flagged for a person"],
    ["Model or API changes", "drift in quality", "model registry, benchmark re-run before each change, test cases as regression"],
], cls="small", widths=["28%", "22%", "50%"]), new_page=False)

# ============================================================================ 12
section("12", "Assumptions and dependencies", """
<ul>
<li>The client holds the rights to process the images, and with cloud models, to send them to the chosen providers.</li>
<li>A machine with an NVIDIA GPU (12 GB or more) is available for local models; cloud models need the client's API keys.</li>
<li>For the Azure options: a subscription and the client's IT policies for Container Apps or AKS, Service Bus, Cosmos DB, Blob Storage, Key Vault and Entra ID.</li>
<li>Someone who knows the notation takes part in marking the reference set and in reviewing disputed diagrams.</li>
</ul>
""", new_page=True)

# ============================================================================ 13
box_ = '<span class="choice"></span>'
section("13", "Decisions requested from the client", table(["#", "Decision", "Options", "Our recommendation", "Client's choice"], [
    ["D1", "Workflow steps 1–11 and outputs (sections 3–4)", "accept · accept with changes", "accept", box_],
    ["D2", "A microservice per step with an orchestrator (5.2)", "no · GPU-heavy services first · every step", "GPU-heavy services first, after phase 3", box_],
    ["D3", "Use of cloud VLMs (7.4)", "never · only when local models disagree · always", "only when local models disagree", box_],
    ["D4", "Hosting", "on the client's premises · the client's Azure tenant", "to be decided with the client's IT", box_],
    ["D5", "Retention of conversational memory (6.4)", "session only · 30 days · until deleted", "30 days, deletable on request", box_],
    ["D6", "Scope of the query agent (6.5)", "per diagram · per page · whole collection", "whole collection, with citations", box_],
    ["D7", "Success criteria (2.3)", "as proposed · other targets", "as proposed", box_],
    ["D8", "Reference set: size and who marks it (9)", "number of pages · client / supplier marks", "50–100 representative pages, marked jointly", box_],
], cls="small decisions", widths=["5%", "28%", "25%", "24%", "18%"]), new_page=False)

# ============================================================================ 14
section("14", "Validation and sign-off", """
<p>By signing, the client confirms the decisions recorded in section 13 and authorises phase 1. Changes requested
are listed below and produce a revised version of this proposal.</p>
<div class="sign">
 <div class="row"><span>Decision</span><span class="opts"><span class="choice"></span> Approved &nbsp;&nbsp; <span class="choice"></span> Approved with the changes below &nbsp;&nbsp; <span class="choice"></span> Not approved</span></div>
 <div class="row"><span>Changes requested</span><span class="line tall"></span></div>
 <div class="two">
  <div><h4>For the client</h4>
   <div class="row"><span>Name</span><span class="line"></span></div>
   <div class="row"><span>Role</span><span class="line"></span></div>
   <div class="row"><span>Date</span><span class="line"></span></div>
   <div class="row"><span>Signature</span><span class="line tall"></span></div></div>
  <div><h4>For the supplier</h4>
   <div class="row"><span>Name</span><span class="line"></span></div>
   <div class="row"><span>Role</span><span class="line"></span></div>
   <div class="row"><span>Date</span><span class="line"></span></div>
   <div class="row"><span>Signature</span><span class="line tall"></span></div></div>
 </div>
</div>
""", new_page=True)

# ============================================================================ appendices
section("A", "Appendix A — Glossary", table(["Term", "Meaning"], [
    ["Existential graph", "Peirce's diagrammatic logic: what is drawn on the sheet is asserted"],
    ["Cut", "an oval drawn round part of a graph: its negation; nesting gives the scope"],
    ["Line of identity", "a heavy line standing for one individual (an existentially quantified variable)"],
    ["Spot", "a word attached to lines of identity: a predicate"],
    ["EGIF", "Existential Graph Interchange Format, a linear text form of an existential graph, e.g. <span class='m'>~[ [*x] (man x) ~[ (mortal x) ] ]</span>"],
    ["First-order logic", "the same meaning as a formula, e.g. ∀x (man(x) → mortal(x))"],
    ["VLM", "vision-language model: a model that reads images and answers in text"],
    ["OCR", "optical character recognition: an engine that reads written text"],
    ["Consensus", "the agreed reading of a diagram or word, from the vote of every tool, with its status"],
    ["Blackboard", "the shared state of a run that every agent reads and writes"],
    ["Orchestrator", "the component that decides which step or agent runs next and coordinates them"],
    ["Embedding, reranker", "a vector that places similar texts close together; a model that scores candidates again, more finely"],
], cls="small tight", widths=["24%", "76%"]))

section("B", "Appendix B — Where it is in the code", "<p>Paths are inside the <span class='m'>drawing_identifier</span> package of the repository, except where noted.</p>" + table(["Part", "Code"], [
    ["Polishing, orientation", "<span class='m'>vision/image_utils.py</span>, <span class='m'>vision/preprocess.py</span>"],
    ["Diagrams first, text cut-out, one picture per diagram", "<span class='m'>vision/diagram_first.py</span>, <span class='m'>agents/perception.py</span>, <span class='m'>agents/parts.py</span>"],
    ["Shapes, lines, nesting, diagrams", "<span class='m'>vision/shapes.py</span>, <span class='m'>vision/lines.py</span>, <span class='m'>vision/topology.py</span>, <span class='m'>vision/diagrams.py</span>"],
    ["Words and meaning", "<span class='m'>agents/reasoning.py</span>, <span class='m'>transcription/</span>, <span class='m'>eg.py</span>"],
    ["VLM readings and checks", "<span class='m'>agents/reasoning.py</span>, <span class='m'>agents/check.py</span>, <span class='m'>vlm/</span>"],
    ["Orchestration", "<span class='m'>agents/orchestrator.py</span>, <span class='m'>agents/lc_graph.py</span> (LangGraph), <span class='m'>agents/lc_tools.py</span>, <span class='m'>agents/planner.py</span>"],
    ["Consensus, database", "<span class='m'>db/consensus.py</span>, <span class='m'>db/repository.py</span>, <span class='m'>db/store.py</span>"],
    ["Embeddings, reranking, search", "<span class='m'>search/</span>, <span class='m'>index.py</span>"],
    ["Test cases, benchmarks, training", "<span class='m'>testcases/</span>, <span class='m'>evaluation.py</span>, <span class='m'>training/</span>, <span class='m'>synthetic/</span>"],
    ["Web application, command line", "<span class='m'>ui*.py</span>, <span class='m'>cli/</span>; the React components in <span class='m'>frontend/</span> at the repository root"],
], cls="small tight", widths=["38%", "62%"]), new_page=False)
