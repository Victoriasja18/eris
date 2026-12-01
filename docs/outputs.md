# Output Formats

The primary output of eris is a tabular TSV report detailing the evolutionary context of every assembled locus.

All output files of a run go in a new folder given with `-o` and are named after it: `-o results/sample_A` writes
`results/sample_A/sample_A_report.tsv` and so on, so `{prefix}` below is the folder's name. If the folder already exists,
the run goes to `results/sample_A_2` (then `_3`, ...), so earlier results are never overwritten.

`{prefix}_report.gff` holds the report's genes as GFF3, each once, with the report's `gene_id` as its `ID`, so the
reported genes can be viewed or joined without the assembly-wide `{prefix}_assembly.gff`. It is skipped with `--no-gff`.

::: eris.io.ReportRow
    options:
      show_root_heading: false
      members: []