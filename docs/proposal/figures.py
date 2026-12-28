"""The proposal's four figures, as inline SVG (vector, so they stay sharp when zoomed)."""

from html import escape

INK = "#1d2939"
MUTED = "#667085"
LINE = "#98a2b3"
BLUE = "#1f4e79"
BLUE_BG = "#e8f0f8"
TEAL = "#0e7c66"
TEAL_BG = "#e3f4ef"
AMBER = "#b54708"
AMBER_BG = "#fef3e2"
VIOLET = "#5b3fb0"
VIOLET_BG = "#efebfa"
GREY_BG = "#f2f4f7"

DEFS = f"""
<defs>
  <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="{LINE}"/></marker>
  <marker id="arrB" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="{BLUE}"/></marker>
  <marker id="arrA" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="{AMBER}"/></marker>
</defs>"""


def svg(w: int, h: int, body: str, label: str) -> str:
    """An SVG canvas of w×h units that scales to the page width, with the arrow markers."""
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{escape(label)}" '
            f'style="font-family:Inter,sans-serif">{DEFS}{body}</svg>')


def box(x, y, w, h, title, sub="", *, fill=BLUE_BG, stroke=BLUE, num=None, dashed=False, title_size=12.5, sub_size=10, rx=8):
    """A rounded box with a title, optional lines of detail and an optional step number in a circle."""
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.3"{dash}/>']
    tx = x + 12
    ty = y + 20
    if num is not None:
        out.append(f'<circle cx="{x + 15}" cy="{y + 16}" r="10" fill="{stroke}"/>'
                   f'<text x="{x + 15}" y="{y + 20}" text-anchor="middle" font-size="11" font-weight="700" fill="#fff">{num}</text>')
        tx = x + 31
    out.append(f'<text x="{tx}" y="{ty}" font-size="{title_size}" font-weight="650" fill="{INK}">{escape(title)}</text>')
    for i, line in enumerate(sub.split("\n") if sub else []):
        out.append(f'<text x="{x + 12}" y="{y + 38 + i * (sub_size + 3.5)}" font-size="{sub_size}" fill="{MUTED}">{escape(line)}</text>')
    return "".join(out)


def chip(x, y, w, h, label, *, fill=BLUE_BG, stroke=BLUE, size=8.4):
    """A small rounded box with one centred label (an agent's name)."""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>'
            f'<text x="{x + w / 2}" y="{y + h / 2 + size * 0.36}" font-size="{size}" font-weight="600" fill="{INK}" text-anchor="middle">{escape(label)}</text>')


def text(x, y, s, *, size=10, fill=MUTED, weight=400, anchor="start", italic=False):
    """A line of text."""
    st = ' font-style="italic"' if italic else ""
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{st}>{escape(s)}</text>'


def arrow(d, *, color=LINE, marker="arr", dashed=False, width=1.4):
    """A path ending in an arrow head."""
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" marker-end="url(#{marker})"{dash}/>'


def lane(y, h, label, fill=GREY_BG):
    """A full-width band with its label on the left (per page, per diagram, collection)."""
    return (f'<rect x="0" y="{y}" width="760" height="{h}" rx="10" fill="{fill}"/>'
            f'<text x="16" y="{y + h / 2 + 4}" font-size="10" font-weight="700" fill="{MUTED}" letter-spacing="1">{escape(label)}</text>')


# --------------------------------------------------------------------------- figure 1: the workflow
def workflow() -> str:
    """Figure 1: the eleven steps in three lanes, from a set of images to search."""
    b = []
    b.append(lane(0, 112, "PER PAGE"))
    b.append(lane(124, 112, "PER DIAGRAM"))
    b.append(lane(248, 150, "COLLECTION"))
    # row 1
    b.append(box(108, 14, 146, 84, "Set of images", "JPG · PNG · TIFF · WebP\nfiles or folders, batch", fill="#fff", stroke=INK))
    b.append(box(268, 14, 150, 84, "Polish the scan", "crop, flatten, binarise,\nturn upright, measure pen", num=1))
    b.append(box(432, 14, 150, 84, "Find diagrams first", "heavy bars, ovals with\ngaps, closed loops", num=2))
    b.append(box(596, 14, 152, 84, "Cut out the text", "prose set aside; one\npicture per diagram", num=3))
    for x0, x1 in ((254, 268), (418, 432), (582, 596)):
        b.append(arrow(f"M{x0},56 L{x1 - 2},56"))
    # 3 -> 4 (fan out)
    b.append(arrow("M672,98 L672,112 L181,112 L181,136"))
    b.append(text(430, 109, "D1 · D2 · … · Dn — each diagram picture is processed on its own, in parallel", size=9.5, fill=BLUE, anchor="middle", weight=600))
    # row 2
    b.append(box(108, 138, 146, 84, "Shapes & nesting", "cuts (ovals), boxes;\ndepth = negation", num=4))
    b.append(box(268, 138, 150, 84, "Lines of identity", "heavy lines; each end\nattached to a word/shape", num=5))
    b.append(box(432, 138, 150, 84, "Words & meaning", "OCR / VLM reading;\nEGIF + first-order logic", num=6))
    b.append(box(596, 138, 152, 84, "Several VLMs", "each diagram read and\nchecked by every model", num=7))
    for x0, x1 in ((254, 268), (418, 432), (582, 596)):
        b.append(arrow(f"M{x0},180 L{x1 - 2},180"))
    # 7 -> 8
    b.append(arrow("M672,222 L672,236 L174,236 L174,260"))
    # row 3
    xs = [108, 236, 364, 492, 620]  # 118 wide, 10 apart
    items = [("Consensus", "one agreed reading,\nauditable", 8, TEAL, TEAL_BG),
             ("Database", "Cosmos DB ready:\nfile·diagram·zone", None, TEAL, TEAL_BG),
             ("Embeddings", "words, meaning,\nlogic of each diagram", 9, TEAL, TEAL_BG),
             ("Reranking", "vector · words ·\nlogic · trust", 10, TEAL, TEAL_BG),
             ("Search & query", "words, sentence,\nEGIF; filters", 11, TEAL, TEAL_BG)]
    for x, (t, s, n, st, fl) in zip(xs, items):
        b.append(box(x, 262, 118 if x != 620 else 128, 80, t, s, num=n, stroke=st, fill=fl, title_size=11.5, sub_size=9.4))
    for i in range(4):
        b.append(arrow(f"M{xs[i] + 118},302 L{xs[i + 1] - 2},302"))
    # the person
    b.append(box(108, 352, 300, 38, "Person: review & corrections — always win", "", fill="#fff", stroke=AMBER, dashed=True, title_size=11))
    b.append(arrow("M172,352 L172,344", color=AMBER, marker="arrA"))
    b.append(box(430, 352, 318, 38, "Text channel → Text-only view, prose blocks", "", fill="#fff", stroke=LINE, dashed=True, title_size=11))
    return svg(760, 400, "".join(b), "The processing workflow, from a set of images to search")


# --------------------------------------------------------------------------- figure 2: microservices
def architecture() -> str:
    """Figure 2: the optional architecture, one service per step behind an orchestrator."""
    b = []
    # clients
    b.append(text(0, 14, "CLIENTS", size=10, weight=700))
    for i, (t, s) in enumerate([("Web UI", "analyse · review · search"), ("Batch / CLI", "sets of images"), ("API consumers", "other systems"), ("Query chat", "questions on results")]):
        b.append(box(i * 192, 22, 176, 46, t, s, fill="#fff", stroke=INK, title_size=12, sub_size=9.5))
    b.append(arrow("M380,68 L380,84"))
    b.append(box(0, 86, 760, 34, "API gateway  ·  authentication (Entra ID)  ·  uploads  ·  result & review API", "", fill=GREY_BG, stroke=LINE, title_size=11.5))
    # orchestrator
    b.append(arrow("M120,120 L120,138"))
    b.append(box(0, 140, 240, 128, "Orchestrator", "workflow graph (DAG) from\nrequires / provides\nrun state = persistent blackboard\nfan-out per diagram · retries ·\ntimeouts · idempotency ·\nhuman-in-the-loop pauses", fill=VIOLET_BG, stroke=VIOLET, sub_size=9.5))
    # bus
    b.append(box(256, 140, 504, 34, "Message bus — commands & events (e.g. Azure Service Bus)", "", fill=GREY_BG, stroke=LINE, title_size=11.5))
    b.append(arrow("M240,157 L254,157"))
    b.append(arrow("M256,166 L242,166"))
    # step services
    svc = [("preprocess", "step 1 · CPU"), ("triage", "step 2 · CPU"), ("separate", "step 3 · CPU"), ("shapes", "step 4 · CPU/GPU"),
           ("lines", "step 5 · CPU"), ("text & OCR", "step 6 · CPU/GPU"), ("EG interpreter", "step 6 · CPU"), ("consensus", "step 8 · CPU"),
           ("indexer", "step 9 · CPU/GPU"), ("search & rerank", "steps 10–11"), ("query agent", "chat · RAG"), ("VLM gateway", "step 7 · routing")]
    for i, (t, s) in enumerate(svc):
        col, row = i % 4, i // 4
        x, y = 256 + col * 128, 190 + row * 50
        hl = t == "VLM gateway"
        b.append(box(x, y, 120, 42, t, s, fill=AMBER_BG if hl else BLUE_BG, stroke=AMBER if hl else BLUE, title_size=11.5, sub_size=9, rx=6))
    for col in range(4):
        b.append(f'<line x1="{316 + col * 128}" y1="174" x2="{316 + col * 128}" y2="188" stroke="{LINE}" stroke-width="1.2"/>')
    # models
    b.append(box(0, 284, 240, 88, "Models behind the VLM gateway", "local GPU pool: Qwen2.5-VL, SmolVLM,\nLlama-Vision (Ollama / vLLM / HF)\ncloud APIs: Claude, GPT, Gemini,\nany LangChain chat model", fill=AMBER_BG, stroke=AMBER, sub_size=9.5))
    b.append(arrow("M640,332 L640,344 L250,344 L250,330 L242,330", color=AMBER, marker="arrA"))
    # data layer
    b.append(text(0, 400, "DATA & PLATFORM", size=10, weight=700))
    data = [("Blob storage", "scans, diagram pictures"), ("Cosmos DB", "files · diagrams · zones"), ("Vector index", "embeddings (AI Search)"),
            ("Key Vault", "API keys, secrets"), ("Observability", "traces · metrics · logs")]
    for i, (t, s) in enumerate(data):
        b.append(box(i * 154, 408, 146, 46, t, s, fill=TEAL_BG, stroke=TEAL, title_size=11.5, sub_size=9))
    b.append(arrow("M500,340 L500,404", dashed=True))
    b.append(text(506, 380, "artefacts by reference, never inside messages", size=9, fill=MUTED, italic=True))
    return svg(760, 462, "".join(b), "Target architecture: one microservice per step, coordinated by an orchestrator")


# --------------------------------------------------------------------------- figure 3: multi-agent framework
def agents() -> str:
    """Figure 3: orchestration modes, agents, blackboard, memory and the query agent."""
    b = []
    # orchestration modes
    b.append(text(0, 12, "ORCHESTRATION MODES", size=10, weight=700))
    modes = [("Fixed workflow", "editable graph (Workflow tab)"), ("LangGraph", "same graph as a state machine"),
             ("VLM planner", "picks the next agent (LangChain tools)"), ("Step by step", "a person clicks each step")]
    for i, (t, s) in enumerate(modes):
        b.append(box(0, 20 + i * 54, 190, 46, t, s, fill=VIOLET_BG, stroke=VIOLET, title_size=11.5, sub_size=9))
    # blackboard
    b.append(box(220, 92, 300, 98, "Blackboard — the run's shared state", "page image · diagram pictures · graph · facts\nreports · re-run requests · feedback · snapshots\nagents never call each other: they read and\nwrite here, declaring requires / provides", fill="#fff", stroke=INK, sub_size=9.5))
    for i in range(4):
        b.append(arrow(f"M190,{43 + i * 54} L218,{120 + i * 12}", color=VIOLET, marker="arrB"))
    # perception agents
    b.append(text(220, 12, "PERCEPTION AGENTS (computer vision)", size=10, weight=700))
    pa = ["preprocess", "triage", "separate", "shapes", "connections", "text_layout", "topology", "diagrams", "eg", "text_blocks"]
    for i, n in enumerate(pa):
        col, row = i % 5, i // 5
        b.append(chip(220 + col * 61, 20 + row * 30, 57, 24, n))
    b.append(arrow("M370,80 L370,90"))
    # vlm agents
    b.append(text(220, 214, "VLM AGENTS", size=10, weight=700))
    va = ["vlm_analyst", "text_reader", "verifier", "diagram_check"]
    for i, n in enumerate(va):
        b.append(chip(220 + i * 76, 222, 72, 26, n, fill=AMBER_BG, stroke=AMBER, size=8.8))
    b.append(arrow("M370,220 L370,192"))
    # A2A
    b.append(box(220, 262, 300, 42, "Agent-to-agent messages (proposed)", "request · critique · propose · accept — via the orchestrator", fill="#fff", stroke=AMBER, dashed=True, title_size=11, sub_size=9))
    # memory
    b.append(text(548, 12, "MEMORY", size=10, weight=700))
    mem = [("Working memory", "the blackboard of a run", False), ("Conversation", "per user thread (checkpoints)", True),
           ("Long-term", "corrections, vocabulary, prefs", True), ("Episodic", "past runs, settings that worked", True)]
    for i, (t, s, prop) in enumerate(mem):
        b.append(box(548, 20 + i * 50, 212, 45, t + (" (proposed)" if prop else ""), s, fill=TEAL_BG, stroke=TEAL, dashed=prop, title_size=11, sub_size=9))
    b.append(arrow("M546,62 L522,110", color=TEAL, marker="arr"))
    # query agent
    b.append(box(548, 226, 212, 78, "Query agent (proposed)", "answers questions with tools:\nsearch · get_diagram · get_page ·\ncompare_readings · explain · re-run", fill=TEAL_BG, stroke=TEAL, dashed=True, title_size=11, sub_size=9))
    b.append(arrow("M548,262 L522,180", color=TEAL, dashed=True))
    b.append(box(0, 248, 190, 56, "Database & search", "diagrams, zones, readings,\nconsensus, vector index", fill=GREY_BG, stroke=LINE, title_size=11, sub_size=9))
    b.append(arrow("M190,276 L218,170", dashed=True))
    return svg(760, 312, "".join(b), "The multi-agent framework")


# --------------------------------------------------------------------------- figure 4: consensus
def consensus() -> str:
    """Figure 4: the tiered cascade for words and the vote on a diagram's meaning."""
    b = []
    b.append(text(0, 12, "WORDS: TIERED CASCADE", size=10, weight=700))
    b.append(text(0, 26, "the next tier is called only when the cheaper engines disagree", size=9.2, italic=True))
    tiers = [("0", "local OCR", "Tesseract · EasyOCR · TrOCR"), ("1", "local VLM ≤ 4B", "Qwen2.5-VL 3B · SmolVLM"),
             ("2", "local VLM > 4B", "Qwen2.5-VL 7B · Llama-Vision"), ("3", "cheap cloud", "fast cloud models"),
             ("4", "mid cloud", "mid-size cloud models"), ("5", "top cloud", "most capable models")]
    for i, (n, t, s) in enumerate(tiers):
        x, y = i * 12, 36 + i * 40
        cloud = int(n) >= 3
        b.append(box(x, y, 300, 32, f"Tier {n} · {t}", "", fill=AMBER_BG if cloud else BLUE_BG, stroke=AMBER if cloud else BLUE, title_size=10.5, rx=6))
        b.append(text(x + 292, y + 20, s, size=8.6, anchor="end"))
        if i < 5:
            b.append(arrow(f"M{x + 150},{y + 32} L{x + 160},{y + 39}", width=1.2))
    b.append(text(0, 290, "vote: similar readings cluster (similarity ≥ 0.85); the winner needs", size=9.4))
    b.append(text(0, 304, "≥ 2 independent engines and ≥ 60 % of the weight.", size=9.4))
    b.append(text(0, 318, "allow_remote = false: no word ever leaves the site (tiers 0–2 only).", size=9.4))
    # diagrams
    b.append(text(404, 12, "DIAGRAMS: VOTE ON THE MEANING", size=10, weight=700))
    srcs = [("pipeline", BLUE, BLUE_BG), ("VLM A", AMBER, AMBER_BG), ("VLM B", AMBER, AMBER_BG), ("person", TEAL, TEAL_BG)]
    for i, (t, st, fl) in enumerate(srcs):
        b.append(chip(404 + i * 90, 22, 82, 26, t, fill=fl, stroke=st, size=10))
        b.append(f'<path d="M{445 + i * 90},48 L{445 + i * 90},56 L580,56" fill="none" stroke="{LINE}" stroke-width="1.1"/>')
    b.append(arrow("M580,56 L580,64", width=1.2))
    steps = [("1 · canonical key", "EGIF with variable names and item order normalised"),
             ("2 · one vote per model family", "the same model on the page and on the crop counts once"),
             ("3 · cluster similar keys", "equivalent graphs fall into the same cluster"),
             ("4 · heaviest cluster wins", "weighted vote; a person weighs 3 and always wins")]
    for i, (t, s) in enumerate(steps):
        y = 66 + i * 54
        b.append(box(404, y, 352, 46, t, s, fill="#fff", stroke=INK, title_size=10.8, sub_size=9, rx=6))
        if i < 3:
            b.append(arrow(f"M580,{y + 46} L580,{y + 52}", width=1.2))
    st = [("confirmed", TEAL, "by a person"), ("consensus", BLUE, "tools agree"), ("single", MUTED, "one tool only"), ("disputed", AMBER, "to review")]
    b.append(arrow("M580,274 L580,282", width=1.2))
    for i, (t, c, s) in enumerate(st):
        x = 404 + i * 90
        b.append(f'<rect x="{x}" y="284" width="84" height="40" rx="20" fill="#fff" stroke="{c}" stroke-width="1.6"/>')
        b.append(text(x + 42, 301, t, size=10.5, fill=c, weight=700, anchor="middle"))
        b.append(text(x + 42, 315, s, size=8.4, anchor="middle"))
    return svg(760, 330, "".join(b), "How the VLM consensus is reached")
