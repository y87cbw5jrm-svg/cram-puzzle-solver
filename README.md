# CRAM puzzle solver

**Live site:** https://y87cbw5jrm-svg.github.io/cram-puzzle-solver/

| File | What it is |
|---|---|
| `index.html` | The page |
| `engine.js` | The solver the page runs |
| `data/` | Puzzles, presets and training data the page loads |
| `cram_cpu.py` | A Python script that runs CRAM's released Sudoku and maze models on a CPU. Its header explains how to use it |

## Running it

The page loads its files over the web, so serve the folder rather than opening `index.html` directly:

```sh
python3 -m http.server 8000
```

Then open http://localhost:8000.

## Credit

CRAM ("Compact Reasoning Associative Memory") is by Prefrontal-AI: https://github.com/Prefrontal-AI/CRAM,
under the Apache-2.0 license. `cram_cpu.py` is an unofficial port of it.
