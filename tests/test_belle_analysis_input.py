import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import basf2 as b2
from ROOT import Belle2
from STEERING_TOOLS import BelleAnalysisBase
from STEERING_TOOLS.BelleAnalysisBase import _RequireFixMdstResult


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

    def test_generator_level_matching_defaults_on_for_belle1_mc(self):
        for mode in ("sMC", "gMC"):
            for enabled in (None, False, True):
                with self.subTest(mode=mode, enabled=enabled), patch(
                    "b2biiConversion.convertBelleMdstToBelleIIMdst"
                ) as convert:
                    tools = BelleAnalysisBase("belle1", mode)
                    tools.setup_IO(Mock(), input_file="input.mdst",
                                   belle1_generator_level_mc_matching=enabled)
                    self.assertEqual(convert.call_args.kwargs["generatorLevelMCMatching"],
                                     True if enabled is None else enabled)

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
        with self.assertRaises(RuntimeError):
            tools.setup_IO(Mock(), belle1_generator_level_mc_matching=False)

    def test_deferred_skim_is_opt_in_for_belle1_signal(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), patch(
                "b2biiConversion.convertBelleMdstToBelleIIMdst"
            ) as convert:
                tools = BelleAnalysisBase("belle1", "sMC")
                path = Mock()
                tools.setup_IO(path, input_file="input.mdst",
                               belle1_apply_skim=not enabled)
                self.assertEqual(convert.call_args.kwargs["applySkim"], not enabled)
                self.assertEqual(convert.call_args.kwargs["saveResultExtraInfo"], enabled)

    def test_deferred_skim_rejects_other_modes_and_late_configuration(self):
        for version, mode in (("belle1", "data"), ("belle1", "gMC"),
                              ("belle2", "sMC")):
            with self.subTest(version=version, mode=mode):
                tools = BelleAnalysisBase(version, mode)
                with self.assertRaises(ValueError):
                    tools.setup_IO(Mock(), belle1_apply_skim=False)
        tools = BelleAnalysisBase("belle1", "sMC")
        tools.has_initialized_conversion = True
        with self.assertRaises(RuntimeError):
            tools.setup_IO(Mock(), belle1_apply_skim=False)

    def test_deferred_skim_checks_and_filters_the_saved_decision(self):
        tools = BelleAnalysisBase("belle1", "sMC")
        path = Mock()
        with patch("STEERING_TOOLS.BelleAnalysisBase.ma.applyEventCuts") as cut:
            tools.apply_belle1_fix_mdst_result(path)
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

    def test_official_trigger_conversion_defaults_off_for_belle1(self):
        for mode in ("data", "sMC", "gMC"):
            for enabled in (None, False, True):
                with self.subTest(mode=mode, enabled=enabled), patch(
                    "b2biiConversion.convertBelleMdstToBelleIIMdst"
                ) as convert, patch("STEERING_TOOLS.BelleAnalysisBase.B2WARNING") as warning:
                    tools = BelleAnalysisBase("belle1", mode)
                    warning.reset_mock()
                    path = Mock()
                    tools.setup_IO(path, input_file="input.mdst", belle1_enable_rec_trg=enabled)
                    expected = False if enabled is None else enabled
                    self.assertEqual(convert.call_args.kwargs["enableRecTrg"], expected)
                    path.add_module.assert_not_called()
                    trigger_warnings = [call for call in warning.call_args_list
                                        if "RecTrg" in call.args[0]]
                    self.assertEqual(len(trigger_warnings), int(expected))

    def test_official_trigger_conversion_rejects_invalid_or_late_configuration(self):
        with self.assertRaises(ValueError):
            BelleAnalysisBase("belle2", "data").setup_IO(Mock(), belle1_enable_rec_trg=True)
        tools = BelleAnalysisBase("belle1", "data")
        tools.has_initialized_conversion = True
        with self.assertRaises(RuntimeError):
            tools.setup_IO(Mock(), belle1_enable_rec_trg=True)
        with self.assertRaises(RuntimeError):
            tools.setup_IO(Mock(), belle1_enable_rec_trg=False)

    def test_repeated_input_setup_without_new_options_is_idempotent(self):
        for version, input_function in (
            ("belle1", "b2biiConversion.convertBelleMdstToBelleIIMdst"),
            ("belle2", "STEERING_TOOLS.BelleAnalysisBase.ma.inputMdst"),
        ):
            with self.subTest(version=version), patch(input_function) as setup_input:
                tools = BelleAnalysisBase(version, "sMC")
                self.assertEqual(tools.setup_IO(Mock(), input_file="input.mdst"),
                                 version == "belle1")
                self.assertEqual(tools.setup_IO(Mock(), output_file="output.root"),
                                 version == "belle1")
                self.assertEqual(tools.output_file, "output.root")
                setup_input.assert_called_once()

    def test_belle2_does_not_add_belle1_trigger_module(self):
        with patch("STEERING_TOOLS.BelleAnalysisBase.ma.inputMdst"):
            tools = BelleAnalysisBase("belle2", "sMC")
            path = Mock()
            tools.setup_IO(path, input_file="input.root")
            path.add_module.assert_not_called()

    def test_skim_settings_configure_hadron_cuts_independently(self):
        for mode in ("data", "sMC", "gMC"):
            for hadron_a, hadron_b in ((False, False), (False, True), (True, False)):
                with self.subTest(mode=mode, hadron_a=hadron_a, hadron_b=hadron_b), patch(
                    "b2biiConversion.convertBelleMdstToBelleIIMdst"
                ) as convert:
                    tools = BelleAnalysisBase("belle1", mode)
                    path = Mock()
                    tools.setup_IO(path, input_file="input.mdst",
                                   belle1_apply_skim=(mode != "sMC"),
                                   belle1_hadron_a=hadron_a, belle1_hadron_b=hadron_b)
                    options = convert.call_args.kwargs
                    self.assertEqual(options["HadronA"], hadron_a)
                    self.assertEqual(options["HadronB"], hadron_b)
                    self.assertTrue(options["enableEvtcls"])
                    self.assertEqual(options["applySkim"], mode != "sMC")
                    self.assertEqual(options["saveResultExtraInfo"], mode == "sMC")
                    path.add_module.assert_not_called()

    def test_hadron_settings_reject_late_configuration(self):
        for option in ("belle1_hadron_a", "belle1_hadron_b"):
            with self.subTest(option=option):
                tools = BelleAnalysisBase("belle1", "sMC")
                tools.has_initialized_conversion = True
                with self.assertRaises(RuntimeError):
                    tools.setup_IO(Mock(), **{option: False})

    def test_default_skim_settings_are_unchanged(self):
        with patch("b2biiConversion.convertBelleMdstToBelleIIMdst") as convert:
            BelleAnalysisBase("belle1", "data").setup_IO(Mock(), input_file="input.mdst")
            options = convert.call_args.kwargs
            self.assertTrue(options["HadronA"])
            self.assertTrue(options["HadronB"])
            self.assertTrue(options["enableEvtcls"])
            self.assertFalse(options["generatorLevelMCMatching"])

if __name__ == "__main__":
    unittest.main()
