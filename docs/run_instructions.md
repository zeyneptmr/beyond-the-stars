# Final execution instructions

For review without private files, open `results/index.html` after unzipping; no execution is needed. For Colab execution, use `notebooks/beyond_the_stars_final.ipynb` and `beyond_the_stars_public_review.zip`; see the root README for the complete flow.

1. Upload the prepared delivery ZIP into the Drive workspace and open the final notebook.
2. Change `DRIVE_WORK_DIR` once. Keep `EXECUTION_MODE='archive'` for the completed study.
3. Restart the runtime if it imported a different `src` directory. Dependencies are installed only when needed.
4. Run sections 1–12 to verify and inspect frozen results. Archive mode never trains or scores text.
5. Section 13 evaluates the fixed star/BERT rules from the 120 final cached texts.
6. Section 14 runs saved-result bootstrap, risk, same-seed stress and HDI comparisons. It creates new private outputs. Human review queues remain unverified and must not be published.
7. Section 15 distinguishes saved replay from actual small-head forward passes on two cached histories.

For a new run, select `reproduce` at the start. All new computation uses separate reproduction directories. Section 7 stops for private reference labels; resume at section 8. Section 11 calls only the full clean matrix plus the three fixed missing-evidence tests, never the 33-combination matrix.

The retained notebook outputs are historical evidence, not proof that this edited revision was executed. The latest supplied local notebook includes executed supplementary bootstrap/HDI outputs, which are retained in the final copy. No models were run during delivery preparation.
