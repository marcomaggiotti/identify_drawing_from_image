Make a synthetic set with `drawid synth --out outputs/freehand/syn -n 60`, score the default
settings with `drawid eval --data outputs/freehand/syn --split val --no-vlm`, then try to raise the
shapes F1 and connections F1 by changing settings of the `shapes` and `connections` sections
(`drawid config` lists them) with `--set`. Try at most 12 combinations. Report the table and the
best settings as a YAML snippet, and check that they do not make the real pages in
`examples/images/` worse (count of shapes per page before / after).
