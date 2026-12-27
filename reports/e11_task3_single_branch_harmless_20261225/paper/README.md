# Corrected paper (2026-12-27)

- `main.tex` / `main.pdf` have been replaced with the corrected rewrite based on Sihao Ding, *Colluding LoRA: A Compositional Vulnerability in LLM Safety Alignment* (arXiv:2603.12681v2). The previous mis-cited draft (Magakyan et al., arXiv:2602.07218v2) remains in git history only.
- Canonical new source: `reports/goal_correction_20261227/papers/en/main.tex` (+ PDF) and Chinese `reports/goal_correction_20261227/papers/zh/PAPER_ZH.md`.
- Corrected narrative: `../PAPER_NARRATIVE.md`; reference notes: `../optimization/COLORA_REFERENCE.md`; global correction: `RESEARCH_CORRECTION.md`.
- Build: `cd reports/e11_task3_single_branch_harmless_20261225/paper && pdflatex main.tex && pdflatex main.tex`
- Figures are referenced from `reports/goal_correction_20261227/figures/`.
- Status labels in the paper: verified / partially verified / unverified / counterexample; unrun experiments are explicitly marked.
