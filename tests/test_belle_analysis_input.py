import unittest
import tempfile
import math
from pathlib import Path
from unittest.mock import Mock, patch

import basf2 as b2
from ROOT import Belle2
from STEERING_TOOLS import BelleAnalysisBase
from STEERING_TOOLS.BelleAnalysisBase import (
    _RequireFixMdstResult, _Belle1TriggerInfo, _Belle1EvtclsInfo,
    _belle1_trigger_values, _belle1_evtcls_values,
)


class BelleInputTests(unittest.TestCase):
    def test_belle1_local_glob_expands_in_sorted_order(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / "e9.mdst", Path(directory) / "e7.mdst"]
            for path in paths:
                path.touch()
            with patch("b2biiConversion.convertBelleMdstToBelleIIMdst") as convert:
                tools = BelleAnalysisBase("belle1", "sMC")
                tools.setup_IO(Mock(), input_file=str(Path(directory) / "e*.mdst"))
                self.assertEqual(convert.call_args.args[0], sorted(map(str, paths)))

    def test_belle1_unmatched_glob_fails_before_conversion(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "b2biiConversion.convertBelleMdstToBelleIIMdst"
        ) as convert:
            tools = BelleAnalysisBase("belle1", "sMC")
            with self.assertRaisesRegex(FileNotFoundError, "No Belle I input files match"):
                tools.setup_IO(Mock(), input_file=str(Path(directory) / "*.mdst"))
            convert.assert_not_called()
            self.assertFalse(tools.has_initialized_conversion)

    def test_belle1_rejects_nonfile_glob_match(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "b2biiConversion.convertBelleMdstToBelleIIMdst"
        ) as convert:
            (Path(directory) / "not_a_file.mdst").mkdir()
            tools = BelleAnalysisBase("belle1", "sMC")
            with self.assertRaisesRegex(ValueError, "not a file"):
                tools.setup_IO(Mock(), input_file=str(Path(directory) / "*.mdst"))
            convert.assert_not_called()

    def test_belle1_non_glob_and_url_are_unchanged(self):
        for value in ("input.mdst", "https://example.test/mdst?ex=55", ["a.mdst", "b.mdst"]):
            with self.subTest(value=value), patch(
                "b2biiConversion.convertBelleMdstToBelleIIMdst"
            ) as convert:
                tools = BelleAnalysisBase("belle1", "sMC")
                tools.setup_IO(Mock(), input_file=value)
                self.assertEqual(convert.call_args.args[0], value)

    def test_belle2_pattern_is_unchanged(self):
        with patch("STEERING_TOOLS.BelleAnalysisBase.ma.inputMdst") as input_mdst:
            tools = BelleAnalysisBase("belle2", "sMC")
            tools.setup_IO(Mock(), input_file="*.root")
            self.assertEqual(input_mdst.call_args.kwargs["filename"], "*.root")

    def test_generator_level_matching_is_opt_in_for_belle1_mc(self):
        for mode in ("sMC", "gMC"):
            for enabled in (False, True):
                with self.subTest(mode=mode, enabled=enabled), patch(
                    "b2biiConversion.convertBelleMdstToBelleIIMdst"
                ) as convert:
                    tools = BelleAnalysisBase("belle1", mode)
                    tools.setup_IO(Mock(), input_file="input.mdst",
                                   belle1_generator_level_mc_matching=enabled)
                    self.assertEqual(convert.call_args.kwargs["generatorLevelMCMatching"], enabled)

    def test_generator_level_matching_rejects_invalid_or_late_configuration(self):
        for version, mode in (("belle1", "data"), ("belle2", "sMC")):
            with self.subTest(version=version, mode=mode):
                with self.assertRaises(ValueError):
                    BelleAnalysisBase(version, mode).setup_IO(
                        Mock(), belle1_generator_level_mc_matching=True)
        tools = BelleAnalysisBase("belle1", "sMC")
        tools.has_initialized_conversion = True
        with self.assertRaises(RuntimeError):
            tools.setup_IO(Mock(), belle1_generator_level_mc_matching=True)

    def test_deferred_skim_is_opt_in_for_belle1_signal(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), patch(
                "b2biiConversion.convertBelleMdstToBelleIIMdst"
            ) as convert:
                tools = BelleAnalysisBase("belle1", "sMC")
                path = Mock()
                tools.setup_IO(path, input_file="input.mdst",
                               preserve_pre_skim_truth=enabled)
                self.assertEqual(convert.call_args.kwargs["applySkim"], not enabled)
                self.assertEqual(convert.call_args.kwargs["saveResultExtraInfo"], enabled)

    def test_deferred_skim_rejects_other_modes_and_late_configuration(self):
        for version, mode in (("belle1", "data"), ("belle1", "gMC"),
                              ("belle2", "sMC")):
            with self.subTest(version=version, mode=mode):
                tools = BelleAnalysisBase(version, mode)
                with self.assertRaises(ValueError):
                    tools.setup_IO(Mock(), preserve_pre_skim_truth=True)
        tools = BelleAnalysisBase("belle1", "sMC")
        tools.has_initialized_conversion = True
        with self.assertRaises(RuntimeError):
            tools.setup_IO(Mock(), preserve_pre_skim_truth=True)

    def test_deferred_skim_checks_and_filters_the_saved_decision(self):
        tools = BelleAnalysisBase("belle1", "sMC")
        path = Mock()
        with patch("STEERING_TOOLS.BelleAnalysisBase.ma.applyEventCuts") as cut:
            tools.apply_belle1_fix_mdst_skim(path)
        path.add_module.assert_called_once()
        cut.assert_called_once_with("eventExtraInfo(FixMdstResult) > 0", path=path)

    def test_missing_fix_mdst_result_fails_explicitly(self):
        for valid, present in ((False, False), (True, False), (True, True)):
            with self.subTest(valid=valid, present=present):
                info = Mock()
                info.isValid.return_value = valid
                info.hasExtraInfo.return_value = present
                with patch.object(Belle2, "PyStoreObj", return_value=info), patch.object(
                    b2, "B2FATAL", side_effect=RuntimeError("missing")
                ) as fatal:
                    if valid and present:
                        _RequireFixMdstResult().event()
                        fatal.assert_not_called()
                    else:
                        with self.assertRaises(RuntimeError):
                            _RequireFixMdstResult().event()
                        fatal.assert_called_once()

    def test_belle1_trigger_is_automatic_and_does_not_enable_unsafe_conversion(self):
        for mode in ("data", "sMC", "gMC"):
            with self.subTest(mode=mode), patch(
                "b2biiConversion.convertBelleMdstToBelleIIMdst"
            ) as convert:
                tools = BelleAnalysisBase("belle1", mode)
                path = Mock()
                tools.setup_IO(path, input_file="input.mdst")
                self.assertFalse(convert.call_args.kwargs["enableRecTrg"])
                path.add_module.assert_called_once()
                self.assertIsInstance(path.add_module.call_args.args[0], _Belle1TriggerInfo)
                tools.setup_IO(path, input_file="input.mdst")
                path.add_module.assert_called_once()

    def test_belle2_does_not_add_belle1_trigger_module(self):
        with patch("STEERING_TOOLS.BelleAnalysisBase.ma.inputMdst"):
            tools = BelleAnalysisBase("belle2", "sMC")
            path = Mock()
            tools.setup_IO(path, input_file="input.root")
            path.add_module.assert_not_called()

    def test_skim_settings_disable_only_hadron_cuts_and_use_safe_evtcls(self):
        for mode in ("data", "sMC", "gMC"):
            with self.subTest(mode=mode), patch(
                "b2biiConversion.convertBelleMdstToBelleIIMdst"
            ) as convert:
                tools = BelleAnalysisBase("belle1", mode)
                path = Mock()
                tools.setup_IO(path, input_file="input.mdst",
                               preserve_pre_skim_truth=(mode == "sMC"),
                               belle1_hadron_skim=False, save_belle1_skim_info=True)
                options = convert.call_args.kwargs
                self.assertFalse(options["HadronA"])
                self.assertFalse(options["HadronB"])
                self.assertFalse(options["enableEvtcls"])
                self.assertEqual(options["applySkim"], mode != "sMC")
                self.assertEqual(options["saveResultExtraInfo"], mode == "sMC")
                self.assertIsInstance(path.add_module.call_args_list[0].args[0], _Belle1EvtclsInfo)
                self.assertIsInstance(path.add_module.call_args_list[1].args[0], _Belle1TriggerInfo)

    def test_default_skim_settings_are_unchanged(self):
        with patch("b2biiConversion.convertBelleMdstToBelleIIMdst") as convert:
            BelleAnalysisBase("belle1", "data").setup_IO(Mock(), input_file="input.mdst")
            options = convert.call_args.kwargs
            self.assertTrue(options["HadronA"])
            self.assertTrue(options["HadronB"])
            self.assertTrue(options["enableEvtcls"])
            self.assertFalse(options["generatorLevelMCMatching"])

    def test_skim_fields_and_candidate_conditions(self):
        evtcls, evtcls2, hadronic = Mock(), Mock(), Mock()
        for manager in (evtcls, evtcls2, hadronic):
            manager.count.return_value = 1
            manager.begin.return_value.__deref__ = Mock(return_value=Mock())
        evt = evtcls.begin.return_value.__deref__.return_value
        had = hadronic.begin.return_value.__deref__.return_value
        evt.flag.side_effect = lambda index: 10 if index == 4 else 0
        for had2, had10, expected_bj, expected_tau in (
            (0, 0, 0, 1), (10, 0, 1, 0), (0, 10, 1, 1), (0, 20, 0, 1),
        ):
            with self.subTest(had2=had2, had10=had10):
                had.hadronic_flag.side_effect = lambda index: {2: had2, 10: had10}.get(index, 0)
                values, missing = _belle1_evtcls_values(evtcls, evtcls2, hadronic)
                self.assertEqual(missing, [])
                self.assertEqual(values["evtcls_flag4"], 10)
                self.assertEqual(values["evtcls_hadronic_flag2"], had2)
                self.assertEqual(values["evtcls_hadronic_flag10"], had10)
                self.assertEqual(values["belle1_hadron_bj_candidate"], expected_bj)
                self.assertEqual(values["belle1_tau_nonhadron_b_candidate"], expected_tau)

    def test_missing_evtcls_is_unknown_and_multiple_rows_fail(self):
        evtcls, evtcls2, hadronic = Mock(), Mock(), Mock()
        for manager in (evtcls, evtcls2, hadronic):
            manager.count.return_value = 0
        values, missing = _belle1_evtcls_values(evtcls, evtcls2, hadronic)
        self.assertEqual(len(missing), 3)
        self.assertEqual(values["belle1_evtcls_valid"], 0)
        self.assertEqual(values["belle1_hadronic_valid"], 0)
        self.assertTrue(math.isnan(values["evtcls_flag4"]))
        self.assertTrue(math.isnan(values["evtcls_hadronic_flag10"]))
        self.assertTrue(math.isnan(values["belle1_hadron_bj_candidate"]))
        self.assertTrue(math.isnan(values["belle1_tau_nonhadron_b_candidate"]))
        evtcls.begin.assert_not_called()
        hadronic.count.return_value = 2
        with self.assertRaisesRegex(RuntimeError, "EVTCLS_HADRONIC_FLAG has 2 rows"):
            _belle1_evtcls_values(evtcls, evtcls2, hadronic)

    def test_skim_candidates_require_their_input_tables(self):
        evtcls, evtcls2, hadronic = Mock(), Mock(), Mock()
        evtcls.count.return_value = 0
        evtcls2.count.return_value = 0
        hadronic.count.return_value = 1
        row = Mock()
        row.hadronic_flag.side_effect = lambda index: 10 if index == 2 else 0
        hadronic.begin.return_value.__deref__ = Mock(return_value=row)
        values, missing = _belle1_evtcls_values(evtcls, evtcls2, hadronic)
        self.assertIn("EVTCLS_FLAG", missing)
        self.assertEqual(values["belle1_hadronic_valid"], 1)
        self.assertEqual(values["belle1_hadron_bj_candidate"], 1)
        self.assertTrue(math.isnan(values["belle1_tau_nonhadron_b_candidate"]))

    def test_trigger_words_for_both_table_formats(self):
        for experiment, words in ((27, [-1, 0x12345678]), (28, [0, -2147483648, 0x12345679])):
            with self.subTest(experiment=experiment):
                manager = Mock()
                manager.count.return_value = 1
                row = Mock()
                manager.begin.return_value.__deref__ = Mock(return_value=row)
                row.final.side_effect = lambda index: words[index]
                values = _belle1_trigger_values(experiment, manager)
                self.assertEqual(values["belle1_trigger_format"], 1 if experiment <= 27 else 3)
                self.assertEqual(values["belle1_trigger_valid"], 1)
                self.assertEqual(values["belle1_trigger_any_final"], 1)
                for index, word in enumerate(words):
                    self.assertEqual(values[f"belle1_trigger_final{index}"], word)
                if len(words) == 2:
                    self.assertTrue(math.isnan(values["belle1_trigger_final2"]))

    def test_trigger_missing_zero_and_multiple_rows_are_distinct(self):
        manager = Mock()
        manager.count.return_value = 0
        values = _belle1_trigger_values(67, manager)
        self.assertEqual(values["belle1_trigger_valid"], 0)
        self.assertTrue(math.isnan(values["belle1_trigger_any_final"]))
        self.assertTrue(math.isnan(values["belle1_trigger_final0"]))
        manager.begin.assert_not_called()
        manager.count.return_value = 1
        row = Mock()
        row.final.return_value = 0
        manager.begin.return_value.__deref__ = Mock(return_value=row)
        self.assertEqual(_belle1_trigger_values(67, manager)["belle1_trigger_any_final"], 0)
        manager.count.return_value = 2
        with self.assertRaisesRegex(RuntimeError, "2 rows"):
            _belle1_trigger_values(67, manager)

    def test_missing_trigger_summary_is_logged_and_marked_unknown(self):
        module = _Belle1TriggerInfo()
        module.belle = Mock()
        module.belle.Rectrg_summary3_Manager.get_manager.return_value.count.return_value = 0
        module.info = Mock()
        module.info.isValid.return_value = True
        module.info.hasExtraInfo.return_value = False
        metadata = Mock()
        metadata.getExperiment.return_value = 67
        metadata.getRun.return_value = 1002
        metadata.getEvent.return_value = 42
        with patch.object(Belle2, "PyStoreObj", return_value=metadata), patch.object(
            b2, "B2WARNING"
        ) as warning:
            module.event()
        self.assertIn("67/1002/42", warning.call_args.args[0])
        values = dict(call.args for call in module.info.addExtraInfo.call_args_list)
        self.assertEqual(values["belle1_trigger_valid"], 0)
        self.assertTrue(math.isnan(values["belle1_trigger_any_final"]))


if __name__ == "__main__":
    unittest.main()
