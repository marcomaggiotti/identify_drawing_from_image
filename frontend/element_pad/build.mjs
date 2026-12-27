// Bundle the element pad (React included) into one file the app serves:
// drawing_identifier/resources/element_pad.js. Run `npm install` once, then `npm run build`.
import { build } from "esbuild";
import { fileURLToPath } from "node:url";

const out = fileURLToPath(new URL("../../drawing_identifier/resources/element_pad.js", import.meta.url));
await build({
  entryPoints: [fileURLToPath(new URL("src/index.jsx", import.meta.url))],
  bundle: true,
  minify: true,
  format: "iife",
  target: ["es2019"],
  jsx: "automatic",
  loader: { ".css": "text" },
  define: { "process.env.NODE_ENV": '"production"' },
  legalComments: "eof",
  banner: { js: "/* The test-case editor's element pad. Built from frontend/element_pad (npm run build): do not edit. */" },
  outfile: out,
});
console.log("wrote", out);
