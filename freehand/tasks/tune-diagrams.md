Tune the `diagrams` step (each diagram cropped). Settings: `diagrams.grow_lines`,
`diagrams.pad_lines`, `diagrams.min_area_lines2`, `diagrams.faint_gray`.
The expected results: `examples/images/two_diagrams_rotated.png` has exactly 2 diagrams (two
"man / wounded" ovals); `examples/images/robber_policeman_graph.jpg` has 1 large diagram;
`examples/images/logic_universal_color.webp` has about 4-5 diagrams in its lower half and none in
the formulas at the top. Write a small script under `outputs/freehand/` that runs these pages for
a grid of settings and counts the diagrams and their boxes, then recommend the settings that
match the expected results best without adding diagrams elsewhere.
