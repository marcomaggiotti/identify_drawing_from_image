Analyse every page in `examples/images/` with `drawid analyze examples/images --no-vlm --steps --out outputs/freehand/review`.
For each page, read its JSON and description and say what looks wrong: shapes that are really
words (many `region` or `polygon` shapes in prose), missed ovals, diagrams cropped badly
(`diagrams` in the JSON, look at the crop sizes), heavy lines not found. Then try
`--cut-far-text` on the pages where prose produced false shapes and compare the counts.
Report a table per page (before / after) and which pages need which setting.
