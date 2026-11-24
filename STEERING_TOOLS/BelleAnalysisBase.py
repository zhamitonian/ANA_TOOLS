#!/usr/bin/env basf2
# -*- coding: utf-8 -*-

###################################################
# Base class for Belle I and Belle II analyses
# Handles differences between Belle I and Belle II
###################################################

## version 3.2.3
## author: wangz
## date: 2026-11-24


import basf2 as b2
import modularAnalysis as ma
import variables.utils as vu
import variables.collections as vc
import csv
import glob
import os
import sys
from variables import variables as var
import string
import random
from .DecayString_parser import parse_decay_chain
from basf2 import B2INFO, B2ERROR, B2DEBUG, B2WARNING


class _EventCutflowCounter(b2.Module):
    def __init__(self, stage):
        super().__init__()
        self.stage = stage
        self.count = 0
        self.set_name(f"Cutflow_{stage}")

    def event(self):
        self.count += 1


class _RequireFixMdstResult(b2.Module):
    def event(self):
        from ROOT import Belle2
        info = Belle2.PyStoreObj("EventExtraInfo")
        if not info.isValid() or not info.hasExtraInfo("FixMdstResult"):
            b2.B2FATAL("FixMdstResult is missing; cannot apply the Belle I skim")


BELLE1_TRIGGER_VARIABLES = [
    "belle1_trigger_valid", "belle1_trigger_format", "belle1_trigger_any_final",
] + [
    f"belle1_trigger_final{index}" for index in range(3)
]


def _belle1_trigger_values(experiment, manager):
    """Return the Belle trigger final words and their diagnostic OR."""
    table_format = 1 if experiment <= 27 else 3
    count = manager.count()
    if count > 1:
        raise RuntimeError(f"Belle trigger summary has {count} rows; expected at most one")
    values = {
        "belle1_trigger_valid": int(count == 1),
        "belle1_trigger_format": table_format,
        "belle1_trigger_any_final": float("nan"),
    }
    words = []
    if count == 1:
        row = manager.begin().__deref__()
        words = [getattr(row, "final")(index)
                 for index in range(2 if table_format == 1 else 3)]
        values["belle1_trigger_any_final"] = int(any(words))
    for index in range(3):
        values[f"belle1_trigger_final{index}"] = (
            words[index] if index < len(words) else float("nan")
        )
    return values


BELLE1_SKIM_VARIABLES = [
    "belle1_evtcls_valid", "belle1_hadronic_valid",
    "evtcls_flag4", "evtcls_hadronic_flag1", "evtcls_hadronic_flag2",
    "evtcls_hadronic_flag10", "belle1_hadron_bj_candidate",
    "belle1_tau_nonhadron_b_candidate",
]


def _belle1_evtcls_values(evtcls, evtcls2, hadronic):
    """Convert evtcls fields without dereferencing missing Panther tables."""
    values = {}
    missing = []
    rows = []
    for name, manager in (("EVTCLS_FLAG", evtcls), ("EVTCLS_FLAG2", evtcls2),
                          ("EVTCLS_HADRONIC_FLAG", hadronic)):
        count = manager.count()
        if count > 1:
            raise RuntimeError(f"{name} has {count} rows; expected at most one")
        if count == 0:
            missing.append(name)
            rows.append(None)
        else:
            rows.append(manager.begin().__deref__())
    flag, flag2, had = rows
    values["belle1_evtcls_valid"] = int(flag is not None)
    values["belle1_hadronic_valid"] = int(had is not None)
    for index in range(20):
        if index in (14, 16):
            continue
        row = flag if index < 10 else flag2
        values[f"evtcls_flag{index}"] = (
            row.flag(index if index < 10 else index - 10) if row is not None else float("nan")
        )
    for index in (0, 1, 2, 3, 4, 5, 10):
        values[f"evtcls_hadronic_flag{index}"] = (
            had.hadronic_flag(index) if had is not None else float("nan")
        )
    values["belle1_hadron_bj_candidate"] = (
        int(had.hadronic_flag(2) > 0 or had.hadronic_flag(10) == 10)
        if had is not None else float("nan")
    )
    values["belle1_tau_nonhadron_b_candidate"] = (
        int(flag.flag(4) != 0 and had.hadronic_flag(2) < 10)
        if flag is not None and had is not None else float("nan")
    )
    return values, missing


class _Belle1EvtclsInfo(b2.Module):
    def initialize(self):
        import ROOT
        legacy_include = os.path.join(os.environ["BELLE2_EXTERNALS_DIR"], "include", "belle_legacy")
        ROOT.gInterpreter.AddIncludePath(legacy_include)
        if not ROOT.gInterpreter.Declare('#include "belle_legacy/tables/evtcls.h"'):
            b2.B2FATAL("Cannot load Belle legacy evtcls table definitions")
        self.belle = ROOT.Belle
        self.info = ROOT.Belle2.PyStoreObj("EventExtraInfo")
        self.info.registerInDataStore()

    def event(self):
        from ROOT import Belle2
        metadata = Belle2.PyStoreObj("EventMetaData")
        values, missing = _belle1_evtcls_values(
            self.belle.Evtcls_flag_Manager.get_manager(),
            self.belle.Evtcls_flag2_Manager.get_manager(),
            self.belle.Evtcls_hadronic_flag_Manager.get_manager(),
        )
        if missing:
            b2.B2WARNING(
                f"Belle evtcls tables {', '.join(missing)} missing for exp/run/event "
                f"{metadata.getExperiment()}/{metadata.getRun()}/{metadata.getEvent()}; "
                "related skim information is unknown"
            )
        if not self.info.isValid():
            self.info.create()
        for name, value in values.items():
            if self.info.hasExtraInfo(name):
                b2.B2FATAL(f"EventExtraInfo already contains {name}")
            self.info.addExtraInfo(name, value)


class _Belle1TriggerInfo(b2.Module):
    def initialize(self):
        import ROOT
        legacy_include = os.path.join(os.environ["BELLE2_EXTERNALS_DIR"], "include", "belle_legacy")
        ROOT.gInterpreter.AddIncludePath(legacy_include)
        if not ROOT.gInterpreter.Declare('#include "belle_legacy/tables/trg.h"'):
            b2.B2FATAL("Cannot load Belle legacy trigger table definitions")
        self.belle = ROOT.Belle
        self.info = ROOT.Belle2.PyStoreObj("EventExtraInfo")
        self.info.isRequired()

    def event(self):
        from ROOT import Belle2
        metadata = Belle2.PyStoreObj("EventMetaData")
        experiment = metadata.getExperiment()
        manager_type = (self.belle.Rectrg_summary_Manager if experiment <= 27
                        else self.belle.Rectrg_summary3_Manager)
        values = _belle1_trigger_values(experiment, manager_type.get_manager())
        if not values["belle1_trigger_valid"]:
            b2.B2WARNING(
                f"Belle trigger summary missing for exp/run/event "
                f"{experiment}/{metadata.getRun()}/{metadata.getEvent()}; trigger decision is unknown"
            )
        if not self.info.isValid():
            self.info.create()
        for name, value in values.items():
            if self.info.hasExtraInfo(name):
                b2.B2FATAL(f"EventExtraInfo already contains {name}")
            self.info.addExtraInfo(name, value)


class BelleAnalysisBase:
    """
    Base class for Belle I and Belle II analyses.
    Manages differences between experiments and provides common functionality.
    """
    
    def __init__(self, belle_version='belle2', analysis_mode='data'):
        """
        Initialize the Belle analysis base
        
        Args:
            belle_version: Belle experiment version ('belle1' or 'belle2')
            analysis_mode: Analysis mode ('data', 'sMC', or 'gMC')
        """
        # Belle experiment version
        self.belle_version = belle_version
        # Analysis mode
        self.analysis_mode = analysis_mode
        self._help_var_setting()
        
        # Initialization state
        self.has_initialized_conversion = False
        
        self.input_file: str = ""
        self.output_file: str = ""
        self.cutflow_enabled = False
        self._cutflow_counters = []
        B2WARNING(f"BelleAnalysisBase initialized with belle_version: {self.belle_version}, analysis_mode: {self.analysis_mode}")
    
    def _help_var_setting(self):
        self.is_belle1 = (self.belle_version == 'belle1')
        self.is_signal_mc = (self.analysis_mode == 'sMC')
        self.is_generic_mc = (self.analysis_mode == 'gMC')
        self.is_MC = self.is_signal_mc or self.is_generic_mc


    @staticmethod
    def get_random_id(size=6, chars=string.ascii_uppercase + string.digits):
        """Generate random ID for unique particle list names"""
        return ''.join(random.choice(chars) for _ in range(size))
    

    def parse_arguments(self):
        """Parse positional steering arguments.

        Accepts up to four positional arguments in order:
            mode    : Analysis mode (data, sMC, gMC) -- optional
            version : Belle version (belle1, belle2) -- optional
            input   : input filename, or a quoted Belle I file pattern (optional)
            output  : output filename (optional)

        Missing values are left as the current object defaults.
        Returns:
            Tuple (belle_version, analysis_mode, input_file_or_None, output_file_or_None)
        """
        import argparse

        parser = argparse.ArgumentParser(add_help=True)
        parser.add_argument('mode', nargs='?', choices=['data', 'sMC', 'gMC'], default=None, help = "Analysis mode: data, sMC, gMC")
        parser.add_argument('version', nargs='?', choices=['belle1', 'belle2'], default=None, help = "Belle version: belle1, belle2")
        parser.add_argument('input', nargs='?', default=None, help = "Input filename; Belle I supports quoted local glob patterns")
        parser.add_argument('output', nargs='?', default=None, help = "Output filename")
        parser.add_argument('--cutflow', action='store_true',
                            help="Write an event-level cutflow CSV")
        args = parser.parse_args()

        # If user didn't provide any positional args, return defaults
        if (args.mode is None and args.version is None and args.input is None
                and args.output is None and not args.cutflow):
            self.cutflow_enabled = False
            return self.belle_version, self.analysis_mode, (self.input_file or None), (self.output_file or None)

        self.cutflow_enabled = args.cutflow

        # Defaults from object
        belle_version = self.belle_version
        analysis_mode = self.analysis_mode
        input_file = self.input_file or None
        output_file = self.output_file or None

        # Update only if positional args were provided by the user
        if args.mode is not None:
            analysis_mode = args.mode
        if args.version is not None:
            belle_version = args.version
        if args.input is not None:
            input_file = args.input
        if args.output is not None:
            output_file = args.output

        # Store normalized values on the object
        self.belle_version = belle_version
        self.analysis_mode = analysis_mode
        self._help_var_setting()
        if input_file is not None:
            self.input_file = input_file
        if output_file is not None:
            self.output_file = output_file

        # Apply environment changes if needed
        B2WARNING(f"Updating BelleAnalysisBase to belle_version={self.belle_version}, analysis_mode={self.analysis_mode}")

        return belle_version, analysis_mode, input_file, output_file

    def add_event_cutflow_counter(self, path, stage):
        """Count events reaching this point in the path when cutflow is enabled."""
        if not self.cutflow_enabled:
            return

        counter = _EventCutflowCounter(stage)
        path.add_module(counter)
        self._cutflow_counters.append(counter)

    def write_cutflow(self, output_file=None):
        """Write registered event counts and efficiencies to a CSV file."""
        if not self.cutflow_enabled:
            return
        if not self._cutflow_counters:
            B2WARNING("Cutflow is enabled, but no event counters were registered")
            return

        if output_file is None:
            output_name = os.path.splitext(os.path.basename(self.output_file or "analysis.root"))[0]
            output_file = os.path.join("cutflow", output_name, "event_cutflow.csv")

        output_dir = os.path.dirname(output_file)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        total_events = self._cutflow_counters[0].count
        previous_count = None
        with open(output_file, "w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["stage", "events", "step_efficiency", "total_efficiency"])

            for counter in self._cutflow_counters:
                step_efficiency = counter.count / previous_count if previous_count else ""
                total_efficiency = counter.count / total_events if total_events else ""
                writer.writerow([
                    counter.stage,
                    counter.count,
                    step_efficiency,
                    total_efficiency,
                ])
                previous_count = counter.count

        B2INFO(f"Event cutflow written to {output_file}")

    def setup_environment(self):
        """Set up environment variables and conditions for the appropriate Belle experiment"""
        if self.is_belle1:
            # Set Belle I specific environment variables
            os.environ["USE_GRAND_REPROCESS_DATA"] = "1"
            os.environ["PGUSER"] = "g0db"
            
            b2.conditions.disable_globaltag_replay()

            b2.conditions.globaltags=['B2BII','BellePID',
                                          'b2bii_beamParameters_with_smearing']
            if self.is_MC:
                b2.conditions.prepend_globaltag('B2BII_MC')
 
            b2.conditions.prepend_globaltag('Legacy_CollisionAxisCMS_Belle')
            b2.conditions.prepend_globaltag('analysis_b2bii')
            B2INFO("Environment set for Belle I analysis")
            return True
        return False
    
    def setup_IO(self, path, input_file=None, output_file=None,
                 preserve_pre_skim_truth=False, belle1_hadron_skim=True,
                 save_belle1_skim_info=False, belle1_generator_level_mc_matching=False):
        """
        Set up input handling for the appropriate Belle experiment
        
        Args:
            path: Analysis path to add modules to
            input_file: Path to input file (defaults to self.input_file).
                Belle I also accepts a local glob pattern or a list of files.
            preserve_pre_skim_truth: For Belle I signal MC, defer the FixMdst
                selection until after the truth ntuple. Call
                apply_belle1_fix_mdst_skim before reconstruction.
            belle1_hadron_skim: Enable FixMdst HadronA/B selection for Belle I.
            save_belle1_skim_info: Safely extract Belle I evtcls and skim inputs.
            belle1_generator_level_mc_matching: Match Belle I MC to generator-level
                particles instead of directly matched simulation particles.
            Belle I trigger summaries are extracted safely after B2BII conversion.
            
        Returns:
            True if Belle I input was set up, False otherwise
        """
        if output_file is not None:
            self.output_file = output_file

        if input_file is None:
            input_file = self.input_file

        if preserve_pre_skim_truth and not (self.is_belle1 and self.is_signal_mc):
            raise ValueError("Pre-skim truth requires Belle I signal MC")
        if preserve_pre_skim_truth and self.has_initialized_conversion:
            raise RuntimeError("Pre-skim truth must be configured before input setup")
        if belle1_generator_level_mc_matching and not (self.is_belle1 and self.is_MC):
            raise ValueError("Generator-level matching requires Belle I MC")
        if belle1_generator_level_mc_matching and self.has_initialized_conversion:
            raise RuntimeError("Generator-level matching must be configured before input setup")
        if (not belle1_hadron_skim or save_belle1_skim_info) and self.has_initialized_conversion:
            raise RuntimeError("Belle I skim settings must be configured before input setup")
            
        if self.is_belle1 and not self.has_initialized_conversion:
            # Import needed modules for conversion
            from b2biiConversion import convertBelleMdstToBelleIIMdst
            if (isinstance(input_file, str)
                    and not input_file.startswith(("http://", "https://"))
                    and glob.has_magic(input_file)):
                input_files = sorted(glob.glob(input_file, recursive=True))
                if not input_files:
                    raise FileNotFoundError(f"No Belle I input files match: {input_file}")
                for filename in input_files:
                    if not os.path.isfile(filename):
                        raise ValueError(f"Belle I input is not a file: {filename}")
                B2INFO(f"Matched {len(input_files)} Belle I input files")
                input_file = input_files

            # Keep the original skim unless the caller explicitly defers it.
            convertBelleMdstToBelleIIMdst(
                input_file, 
                enableNisKsFinder=True,
                enableEvtcls=not save_belle1_skim_info,
                HadronA=belle1_hadron_skim,
                HadronB=belle1_hadron_skim,
                enableRecTrg=False,
                applySkim=not preserve_pre_skim_truth,
                saveResultExtraInfo=preserve_pre_skim_truth,
                generatorLevelMCMatching=belle1_generator_level_mc_matching,
                path=path
            )

            if save_belle1_skim_info:
                path.add_module(_Belle1EvtclsInfo())
            path.add_module(_Belle1TriggerInfo())
            self.has_initialized_conversion = True
            return True
        elif not self.has_initialized_conversion:
            # Standard Belle II input
            ma.inputMdst(environmentType='default', filename=input_file, path=path)
            self.has_initialized_conversion = True
            return False
            
        return self.is_belle1

    def apply_belle1_fix_mdst_skim(self, path):
        """Apply the saved FixMdst decision after recording pre-skim truth."""
        path.add_module(_RequireFixMdstResult())
        ma.applyEventCuts('eventExtraInfo(FixMdstResult) > 0', path=path)
    
        
    def setup_common_aliases(self):
        """Set up common aliases used for all Belle analyses"""
        # CMS frame kinematics
        var.addAlias('p_CMS', 'useCMSFrame(p)')
        var.addAlias('E_CMS', 'useCMSFrame(E)')
        var.addAlias('pt_CMS', 'useCMSFrame(pt)')
        var.addAlias('px_CMS', 'useCMSFrame(px)')
        var.addAlias('py_CMS', 'useCMSFrame(py)')
        var.addAlias('pz_CMS', 'useCMSFrame(pz)')
        var.addAlias('cosTheta_CMS', 'useCMSFrame(cosTheta)')
        var.addAlias('theta_CMS', 'useCMSFrame(theta)')
        var.addAlias('phi_CMS', 'useCMSFrame(phi)')
        
        # Useful aliases for both Belle I and Belle II
        var.addAlias('clusterE_NaN', 'ifNANgiveX(clusterE, -1)')
        var.addAlias('EoverP', 'formula(ifNANgiveX(clusterE, -1) / p)')
        var.addAlias('ROE_extraE', 'roeEextra(goodGamma)')
        var.addAlias('ROE_nTracks', 'nROE_Charged(goodGamma)')
        
        # Angular variables
        var.addAlias('daughterAngle_CMS', 'useCMSFrame(daughterAngle(0,1))')
        var.addAlias('daughterAngle_LAB', 'daughterAngle(0,1)')
        var.addAlias('RECM', 'formula((E_CMS**2 - p_CMS**2)**0.5)')
        var.addAlias('REC2M','formula(E_CMS**2 - p_CMS**2)')
        var.addAlias('Umiss', 'formula(E_CMS - p_CMS)')

        #
        var.addAlias('isSig',"ifNANgiveX(isSignal, -1)")

        # PID variables - different for Belle I vs Belle II
        if self.is_belle1:
            var.addAlias('Lkpi', 'atcPIDBelle(3,2)')
            var.addAlias('Lppi', 'atcPIDBelle(4,2)')
            var.addAlias('Lpk', 'atcPIDBelle(4,3)')
            var.addAlias('Lke', 'atcPIDBelle(3,0)')
            var.addAlias('Lpie', 'atcPIDBelle(2,0)')
        else:
            var.addAlias('Lkpi', 'binaryPID(321,211)')
            var.addAlias('Lppi', 'binaryPID(2212,211)')
            var.addAlias('Lpk', 'binaryPID(2212,321)')
            var.addAlias('Lke', 'binaryPID(321,11)')
            var.addAlias('Lpie', 'binaryPID(211,11)')
        
        # Trigger
        var.addAlias('hieftdl', 'L1FTDL(hie)')
        var.addAlias('hiepsnm', 'L1PSNM(hie)')
        var.addAlias('hiescale', 'L1Prescale(hie)')
        var.addAlias('sttftdl', 'L1FTDL(stt)')
        var.addAlias('sttpsnm', 'L1PSNM(stt)')
        var.addAlias('sttscale', 'L1Prescale(stt)')


    # Default truth variables per selector.
    # Selectors: "all", "final" (no daughters), "composite" (has daughters),
    # a particle name (e.g. "K+"), or a particle prefix (distinguishes same-name particles).
    DEFAULT_TRUTH_VARIABLES = {
        "all": ['E_CMS', 'p_CMS', 'cosTheta_CMS', 'phi_CMS', 'px_CMS', 'py_CMS', 'pz_CMS'],
        "vpho": ['m2Recoil', 'pRecoilTheta'],
        "K+": ['dr', 'dz'],
        "K-": ['dr', 'dz'],
        "pi+": ['dr', 'dz'],
        "pi-": ['dr', 'dz'],
    }

    @staticmethod
    def _select_truth_variables(p, spec):
        """Return the de-duplicated variable names of particle p matched by the selectors in spec."""
        names = []
        for selector, val in spec.items():
            matched = (selector == "all"
                       or (selector == "final" and not p.daughters)
                       or (selector == "composite" and bool(p.daughters))
                       or selector in (p.name, p.prefix))
            if matched:
                names += list(val(p) if callable(val) else val)
        return list(dict.fromkeys(names))

    def setup_mc_truth_general(self, path, decay_chain, output_file=None,
                               variables=None, extra_variables=None):
        """
        Set up MC truth information with configurable decay structure
        
        Args:
            path: Analysis path to add modules to
            output_file: Output file path for ntuple
            decay_chain: Decay chain string parsed by parse_decay_chain
            variables: Dict {selector: variable list (or callable)} that replaces
                DEFAULT_TRUTH_VARIABLES entirely (None: use the defaults).
                Selector (dict key) decides which particles of the decay chain get the variables:
                    "all"       every particle
                    "final"     particles without daughters (final state)
                    "composite" particles with daughters
                    "K+", "phi" particle name, matches all particles with this name
                    p.prefix    particle prefix, matches one specific particle
                                (use it to distinguish same-name particles)
                Value is either a list of basf2 variable names, or a callable
                f(p) -> list that receives the particle info object, e.g.
                    lambda p: ['dr'] if p.mother.name == 'phi' else []
                A particle matched by several selectors gets the union (duplicates removed).
                Example:
                    variables={"all": ['E_CMS', 'p_CMS'],
                               "K+": ['dr', 'dz'],
                               "final": ['charge']}
            extra_variables: Same format as variables, merged on top of the
                (default or user) variables. A list is appended to the list of the
                same selector; a callable replaces it.
                Example: extra_variables={"phi": ['M'], "final": ['theta']}
        
        Returns:
            List of truth variable names. The truth ntuple has one row per
            selected candidate, not necessarily one row per input event.
        """
        if output_file == None:
            output_file = self.output_file
        
        # Create particle info objects with full list names
        particles = parse_decay_chain(decay_chain)
        firstP = particles[0]

        # Fill particle lists from MC
        for p in particles:
            if len(p.daughters) ==0:
                #ma.fillParticleListFromMC(p.list_name, f'genMotherPDG == {p.mother.pdg} and mcPrimary>0', path=path)
                ma.fillParticleListFromMC(p.list_name, 'mcPrimary>0', path=path)

        # Reconstruct decay chain (bottom-up)
        for p in reversed(particles):
            if p.get_decay_string():
                B2WARNING(f"MC truth reconstructing decay: {p.get_decay_string()}")
                ma.reconstructDecay(p.get_decay_string(), ' ', path=path)

        # use dM to avoid miscombination
        dM_sum = ""
        for p in particles:
            if p.name != "vpho" : 
                dM_sum += firstP.get_daughter_access_string(p, "abs(dM)") 
                dM_sum += " + "
        dM_sum = dM_sum[:-2]  # Remove last " + "

        var.addAlias('dM_sum', dM_sum)

        ma.rankByLowest(firstP.list_name, 'dM_sum', numBest= 1 , path=path)

        # Build the variable spec: defaults (or user override) + extras
        spec = {k: v for k, v in (DEFAULT_TRUTH_VARIABLES if variables is None else variables).items()}
        for key, val in (extra_variables or {}).items():
            if callable(val) or callable(spec.get(key)):
                spec[key] = val
            else:
                spec[key] = list(spec.get(key, [])) + list(val)

        # Add daughter variables selected according to the decay chain
        for p in particles:
            names = self._select_truth_variables(p, spec)
            p.variables = vu.create_aliases(names, firstP.get_daughter_access_string(p, "{variable}"), p.prefix)

        # Combine all truth variables
        truth_vars =  []
        for p in particles:
            truth_vars += p.variables
        
        # Save to event extra info
        for var_name in truth_vars:
            ma.variablesToEventExtraInfo(firstP.list_name, variables={var_name: var_name}, path=path)
        
        ma.variablesToNtuple(firstP.list_name, truth_vars, filename=output_file, treename='truth', path=path)
        
        return truth_vars


"""
version history:
v2.0.0
- 2025.12.16

v3.0.0
- 2026-06-25
- remove save_variables_before_fitting_general and standard variable collection
- optimize argument parsing  
- move class MC particle to DecatString_parser.py

core principles: this is just a helper class, physics analysis part shall not be included here

v3.1.0
- 2026-10-10
- setup_mc_truth_general: add support for specifying custom truth variables for each particle type 

v3.2.0
- 2026-11-21
- add cut flow module

v3.2.1
- 2026-11-23
- fix belle1 truth level MC reconstruction problem

v3.2.2
- 2026-11-23
- support local Belle I input glob patterns and reject unmatched patterns

v3.2.3
- 2026-11-24
- save Belle I trigger and skim-related branches

"""