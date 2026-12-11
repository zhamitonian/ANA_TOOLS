# ANALYSIS TOOLS

A collection of utility classes for Belle and Belle II analyses.

## Installation

```bash
pip install -e .
```

## LSF log retries

`lsf_log_parser log/ --resubmit resubmit.sh --output status.json` groups logs
by directory and original filename, stripping trailing
`.retry.YYYYMMDD_HHMMSS.JOBID` segments. By default only the latest submission
is fully parsed, before status or exit-code filters are applied. Submission
times come from LSF headers, with retry filename timestamps as a fallback and
job IDs breaking equal-time ties. Modification and completion times are not used.

Use `--all-attempts` for the previous per-log reporting behavior. Reports show
scanned log, logical job and superseded attempt counts; JSON records include
`attempt_count` and `attempt_paths`. Ambiguous or unreadable attempt ordering
is reported as `Error`, not replaced by an older result. A latest incomplete
log remains `Unknown` and is not automatically resubmitted.

Retry commands use the original filename without stacking retry suffixes.
When no matching jobs can be resubmitted, the requested script is replaced
with a comment-only script so stale commands cannot be accidentally reused.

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

For Belle I signal and generic MC, `setup_IO` defaults to generator-level MC
matching. Pass `belle1_generator_level_mc_matching=False` before input setup
to use direct matching. Belle I data does not use generator-level matching.
This affects matching of tracks as well as photons.
For Belle I signal MC, `belle1_apply_skim=False` defers the FixMdst selection and saves its result; call `apply_belle1_fix_mdst_result` after writing the pre-skim truth ntuple and before reconstruction. The `belle1_hadron_a` and `belle1_hadron_b` options independently control the corresponding FixMdst selections and default to `True`. These replace `preserve_pre_skim_truth`, `belle1_hadron_skim`, and `apply_belle1_fix_mdst_skim`; their callers must be updated.

The existing tagged ISR phiKK steering uses the converted
`gamma:mdst` list for Belle I data and MC; Belle II keeps its existing photon
list. Compare old and new results on the same input before production: a
matched photon is not necessarily the ISR photon, and its MC ancestry requires
separate validation.

## Belle I trigger summaries

`setup_IO` disables official B2BII trigger summary conversion by default for
Belle I data and MC. Pass `belle1_enable_rec_trg=True` before input setup to
enable it only when the expected summary table is present in every event. It
stores two `rectrg_summary_m_finalN` words for experiment <= 27, or three
`rectrg_summary3_m_finalN` words for later experiments, in `EventExtraInfo`.
An analysis must explicitly save the desired values in its ntuple. When the
conversion is disabled, these fields are not populated. This does not run TSIM
or apply a trigger selection.

The converter directly dereferences the expected summary table and does not
decode `MDST_TRG`. It may fail when the summary is missing, including for
Belle data where trigger information exists only in `MDST_TRG`. It stores
words as floats, which can lose bits; these values cannot reliably reconstruct
individual trigger bits. Input, FTDL and timing are not saved.
The former `BELLE1_TRIGGER_VARIABLES` and `belle1_trigger_*` fields have
been removed; analyses that import or consume them must be migrated.

For a trigger efficiency, retain unique event IDs and input provenance and
use a suitable pre-trigger or independent reference sample. Validate TSIM
initialization, timing, relevant trigger bits and prescales before interpreting
any ratio as a physics efficiency.

## Belle I skim information

`BelleAnalysisBase` enables the official B2BII EVTCLS conversion for Belle I.
It writes `evtcls_flag0–19` except 14 and 16 and
`evtcls_hadronic_flag0–5` to `EventExtraInfo`; analyses must explicitly
request the values to save them in an ntuple. The converter directly accesses
the first row of each EVTCLS table and may fail if a table is missing.

The former `save_belle1_skim_info` option, `BELLE1_SKIM_VARIABLES` list,
validity fields, candidate fields and `evtcls_hadronic_flag10` have been
removed. Existing steering scripts that import the list or use that option
must be migrated before they can run; the phiKK steering has been migrated,
but its downstream processor has not. Previously produced files are unchanged.
The official fields are classification inputs, not verified skim membership.

