# Progress log

## P0 — Recon (done)
- Shipped MATH k=4 portfolio W1..W4 = Flow_12/21/27/30 (exact 119/119 match); = CuraFlow's k*-1 subset; test scores+costs ship only for these 4; MATH type recoverable for all 605 queries.
- Found: shipped checkpoints were selected on TEST (stored result = max-epoch test_result, all 4 benchmarks); portfolio workflow code is NOT shipped (B1) -> P4 uses a reconstruction.
- Evidence: results/p0/*.csv, results/NOTES.md, results/BLOCKERS.md.

## P1 — Reproduce (done)
- inference.py on CPU reproduces all 4 shipped selectors exactly (|d|<=6e-8, 100% per-query agreement); accuracies = paper Table 1 (MATH 69.34, AMC 67.94, MBPP 84.26, DROP 83.49).
- CuraFlow rerun matches the reference CSV exactly for k=1..6 (coverage, tie-break corr, tie counts, members); k*=5 at tau=0.96.
- Mismatches (findings): MBPP cost 1.66 vs paper 1.62 (1e-3 $/q); shipped k=4 != k*=5 but equals k*-1 (paper passes k* and k*-1).

## P2 — Stage-2 robustness (done, primary)
- Baseline k*=5 clears tau=0.96 by 0.10 pp = 0.12 of one query (0.84 pp); k=5 has 5 exact coverage ties and k=4 (shipped) 1, so membership is decided by the correlation tie-break.
- k* never moves under LOO (0/31) or query removal (0/119) - removal shifts coverage and cutoff together - but 340/3689 single score flips change k* and 1097/3689 change membership; dropping any of F12/F21/F27/F30 swaps the portfolio to Jaccard 0.11; bootstrap k* in {2..6}, baseline set recovered in 0.2% of resamples.
- Engine verified against unmodified CuraFlow on 31 sampled perturbed pools (31/31 exact): results/p2/verify_against_curaflow.csv. Figures: results/figures/p2_*.png.

## P3 — Stage-3 noise floor (done)
- Retraining with the shipped seed 1881 reproduces 69.34 exactly (69.34); over seeds 0-9 the authors' test-selected protocol gives 68.17 +/- 0.54, no selection (last epoch) 67.28 +/- 0.42, val-selected (24 queries) 62.22 +/- 1.45 (mostly collapses to always-W3).
- Best single workflow 63.99, oracle 83.74; seeds agree on 0.85 of per-query routes (no selection), 0.69 (test-selected).
- Val-based hyper-parameter selection cannot separate the 6 configs (mean val 0.672-0.684). Outputs: results/p3/*, results/figures/p3_noise_floor.png.

## P4 — Workflow modification (done, API blocked -> no-API substitutes)
- Real re-execution blocked: OpenAI key has no credit (B6, $0 spent). W2 reconstruction + 3 single-point edits + runner + description embedding are implemented and mock-tested (experiments/p4_run_all.sh).
- Execution noise measured from shipped 3-run labels: fixed-graph 2.3-2.8% per query (AMC). Re-executing the MATH pool at that rate changes k* in 0.98 (0.44 difficulty-weighted) and members in 1.00 of 200 draws.
- Simulated single-point edits of W2 (5 paired seeds, no-selection protocol): degradations -3.1 pp and Precalc improvement +5.3 pp are real; cost-only and description zero/random/permute are within noise; giving W2 W4's description re-routes 41% of queries. Outputs results/p4/*.

## P5 — Interpretation (done)
- Stage 2: 82% of k*-changing flips are new solves on never-solved queries (ceiling inflation); 71% of member-only changes re-order exactly tied optima - mechanistic, not workflow properties.
- Stage 3: improvement edits propagate by query similarity/type (moved 0.59 vs 0.30; Precalc W2 share +58 pp); degradations move the targeted type correctly (-16 pp NT) but spill toward W2 on other types (unexplained).
- Verdicts vs noise floors in results/p5/verdicts.csv (pre-stated rule + strict sensitivity rule; BORDERLINE flagged).

## P6 — Deliverables (built; clean-rerun check pending)
- README.md (2 Letter pages, 5 sections, every number generated from results/p6_numbers.json), RUN_AND_DETAILS.md, slides/FlowBank_Robustness.pptx (+pdf, 12 slides incl. 1 backup, notes 10:45).
- experiments/p6_check.py: every number in README and slides (text + notes) is sourced from results/; pptx passes the OOXML validator; slides rendered and inspected.
- Next: full clean rerun in a fresh clone and diff of results/ (CHECKLIST.md).

## P6 — Deliverables + final check (done)
- Independent claim-level review -> 25 issues fixed (denominators, [sim] tagging, overclaims, stale docs); README 2 pages, slides 12 (notes 10:45), every number sourced (p6_check.py).
- Clean re-run in a fresh clone (run_all.sh --clean) found 2 bugs (missing _cache dir; a hand-typed number) - fixed. Stage 0-2 identical; Stage-3 training not bit-identical across CPU types (<=0.49 pp on seed means).
- The clean single-command run is now the canonical results/; README/slides regenerated; results/CHECKLIST.md, rerun_comparison.csv, rerun_key_metrics.csv.


## P6 — Simplified deck review and fixes (done)
- The team's hand-made slides/FlowBank_Robustness_new.pptx was reviewed claim by claim. Main problems: a broken chart line in the .pptx, a wrong backup title, the replication result missing, and noise floors and caveats missing.
- experiments/p6_edit_new_deck.py rebuilds the fixed deck from its first commit, reading every number from p6_numbers.json (+2 keys: mech_member_same_k_n/pct). It writes the PDF with the Inter font. Notes total 11:15.
- A second independent audit found 5 must-fix issues the first edit introduced; all are fixed. p6_check.py now covers both decks: 0 unsourced numbers. The validator passed; rebuilding is byte-identical.

## P6 — Simplified deck: team follow-up (done)
- At the team's request, the "Our study in one picture" overview is kept as slide 2 and the replication result is its own new slide 4 (13 slides incl. 1 backup; notes total 11:40, superseding the 11:15 above).
- Title slide: the name after the paper line was removed; the course label reads "CMSC848A COURSE PROJECT" (title slide top-left, and the bottom-left footer of every slide). Overview: PERTURB now includes queries, "portfolio" replaces "bank" in the tagline, the build-note footer was replaced.
- An independent review (3 reviewers + adversarial verifiers) found no layout or number problems; its confirmed wording fixes (noise-floor overclaim, undefined "portfolio", repeated question, stale CHECKLIST/app.xml counts) are applied. p6_check: 0 unsourced; validator passed.

## P6 — Final deck named; README points to it (done)
- slides/FlowBank_Robustness_new.pptx/.pdf renamed to slides/FlowBank_Robustness_final.pptx/.pdf (git mv; content unchanged). p6_edit_new_deck.py still rebuilds it from the team's first commit (identical parts).
- README (p6_make_readme.py) now links the final PDF and .pptx; p6_check / CHECKLIST / RUN_AND_DETAILS use the new name. p6_check: 0 unsourced.
- For the public course repo the auto-generated draft deck (slides/FlowBank_Robustness.pptx/.pdf) is left out; only the final deck is published.
