# Paper draft (CoLoRA-aligned structure)

- `main.tex` — full English research-paper draft (7 pages, two-column), modeled on the CoLoRA paper structure and method perspective while using **only verified local experimental results**.
- `main.pdf` — compiled PDF (`pdflatex` twice; no BibTeX required).
- Build: `cd reports/e11_task3_single_branch_harmless_20261225/paper && pdflatex main.tex && pdflatex main.tex`
- Numbers are curated in `../PAPER_NUMBERS.json` and archived in `../optimization/key_results/archive/`.
- **Unrun experiments** are visibly marked in red `[UNRUN EXPERIMENT: ...]` in `main.tex` §8 (50-sample/client sensitivity, adaptive detector stress test, pku_s2026 β=1.22 detection re-optimization). They are intentionally left blank, not fabricated.
- This is a preliminary anonymous draft; author list/venue are placeholders and should be reviewed before submission.
