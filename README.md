# ANALYSIS TOOLS

A collection of utility classes for Belle and Belle II analyses.

## Installation

```bash
pip install -e .
```

## Belle I input patterns

`BelleAnalysisBase.setup_IO` accepts a quoted local glob pattern for Belle I
inputs. Matches are sorted and passed to the Belle I converter as a file list;
an unmatched pattern raises an error. For example, an analysis using
`BelleAnalysisBase.parse_arguments` can be run with:

```bash
python3 analysis.py sMC belle1 '/path/to/sample/sim/*.mdst' output.root
```

This processes the matched files in one job. Process different physics samples
separately; Belle II inputs and Belle process URLs retain their existing handling.

