# Rebuild the R3 report

The generator reads signed-off experiment CSVs. A run directory, plan, progress
receipt or development preflight is insufficient to generate a service result.
Each numerical statement and table row cites its bundle-relative source with a
one-based CSV line number. The header is line one. The packaged historical
anchor index can replace the original R2 source for standalone rebuilds.

    python -B r3/reporting/report.py --bundle /path/to/RankingContracts_R3
    python -B r3/reporting/audit.py /path/to/RankingContracts_R3

For IEEEtran compilation, use the optional argument
`--tex-scratch /path/to/private/build` with `audit.py`. This needs
pdflatex, IEEEtran, booktabs and Poppler. The script checks all CSV references,
compiles only in the scratch directory, rejects overfull lines and renders the
pages for visual inspection. The experiment result directories are read-only
inputs to both reporting commands.

The independent final-archive check reads the ZIP directly. It recomputes
coverage from the packed native before/after answer streams, Recall@10 from the
stored exhaustive labels, all four service scans from per-seed wall times, and
every measured 10M service reply from the bundled per-epoch native oracle and
attribute revisions. Run with NumPy installed:

    python -B r3/reporting/audit_final.py RankingContracts_results_R3_YYYYMMDD.zip
