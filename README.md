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

For Belle I MC, `setup_IO(..., belle1_generator_level_mc_matching=True)` uses
generator-level MC matching; the default remains direct matching. Configure it
before input setup. This affects matching of tracks as well as photons.
The tagged ISR phiKK steering enables it for Belle I MC and uses the converted
`gamma:mdst` list for Belle I data and MC; Belle II keeps its existing photon
list. Compare old and new results on the same input before production: a
matched photon is not necessarily the ISR photon, and its MC ancestry requires
separate validation.

## Belle I trigger summaries

`BelleAnalysisBase` automatically reads the Belle I trigger summary for
Belle I input. An analysis must explicitly save `BELLE1_TRIGGER_VARIABLES`
to include them in its output. This requires the Belle legacy headers in the
basf2 externals. It does not run TSIM or add trigger effects to an existing
sample; missing summaries are marked unknown.

The tagged ISR phiKK steering writes these variables in its reconstructed
candidate `event` tree, after its offline selections.

* `belle1_trigger_valid` is 1 when the expected summary table has one row,
  and 0 when it is missing; missing rows are logged and their decision and
  words are NaN, not trigger failures. Multiple rows are an error.
* `belle1_trigger_format` is 1 for experiment <= 27 (`RECTRG_SUMMARY`,
  two final words), otherwise 3 (`RECTRG_SUMMARY3`, three final words).
* `belle1_trigger_finalN` stores final word N as a float, as in the B2BII
  conversion. Word 2 is NaN for format 1. Float rounding can lose bits, so
  these branches must not be used to recover individual trigger bits.
* `belle1_trigger_any_final` is the diagnostic OR of all available final
  words, calculated before float conversion (0 or 1), or NaN if the summary
  is missing. It is not a validated analysis trigger selection.

For example:

```bash
python3 tagged_ISRphiKK_analysis.py sMC belle1 '/path/to/sample/*.mdst' output.root
```

For an offline-selected efficiency, count unique event IDs (including
experiment, run, event and production) from the candidate tree before
applying a trigger cut, and distinguish missing summaries from failed
decisions. If IDs are reused across inputs, also retain input provenance.
The input must also contain events before trigger selection. Validate TSIM
initialization, timing, relevant trigger bits and prescales before
interpreting any ratio as a physics efficiency.

## Belle I skim information

The tagged ISR phiKK steering runs FixMdst with `HadronA=False` and
`HadronB=False`, retaining its other configured corrections and selections.
For signal MC, the remaining FixMdst selection is still deferred until after
the truth ntuple. Other users of `BelleAnalysisBase` retain the original
HadronA/B defaults.

The steering saves these variables in the reconstructed `event` tree:

* `belle1_evtcls_valid` and `belle1_hadronic_valid` indicate whether the
  corresponding input table is present. A missing table is logged and its
  fields and dependent candidates are NaN; multiple rows are an error.
* `evtcls_flag4` and `evtcls_hadronic_flag1`, `evtcls_hadronic_flag2`,
  `evtcls_hadronic_flag10` preserve the inputs needed to study tau and
  hadronic skim conditions.
* `belle1_hadron_bj_candidate` is
  `evtcls_hadronic_flag2 > 0 or evtcls_hadronic_flag10 == 10`, following
  the Belle `HadronSkim` source.
* `belle1_tau_nonhadron_b_candidate` is
  `evtcls_flag4 != 0 and evtcls_hadronic_flag2 < 10`, following the
  `tau_skimA` module's output condition.

These are reconstructed **candidate conditions**, not independently verified
official dataset membership: upstream selection, production configuration and
catalogue aliases must also match. In particular, the full `tau_skimAorB`
definition has not been established for all datasets. Do not treat unknown
values as failures or apply the candidate union as an official MC skim until
the definitions have been validated for the data being used. The two skim
datasets can overlap and should not be combined by simply adding event counts.

When `save_belle1_skim_info=True`, `BelleAnalysisBase` safely extracts evtcls
fields instead of enabling the built-in converter's unchecked table access.
The standard converted field names remain available, with additional flag 10.

