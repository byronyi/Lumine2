"""config.py: every setting is declared once, typed, documented and read through it."""
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sash import config

# Variables owned by CUDA, PyTorch, CUTLASS or the OS rather than this project.
EXTERNAL = {"CUDA_VISIBLE_DEVICES", "XDG_CACHE_HOME", "TORCH_EXTENSIONS_DIR",
            "TORCH_CUDA_ARCH_LIST", "CUTE_DSL_ARCH", "CC", "CUDA_PATH", "CUDA_HOME"}


class ApplyDefaultsTests(unittest.TestCase):
    def test_every_static_default_and_the_attention_backend_are_filled_in(self):
        env = {}
        config.apply_defaults(env)
        self.assertEqual(env["ATTENTION_BACKEND"], config.recommended_backend())
        for setting in config.SETTINGS:
            if setting.default is not None:
                self.assertEqual(env[setting.name], setting.default, setting.name)
        self.assertNotIn("MODEL_PATH", env)
        self.assertNotIn("UNIFIED_DECODE_GRAPH", env)  # hardware-dependent default

    def test_explicit_values_win_and_applying_twice_changes_nothing(self):
        env = {"ATTENTION_BACKEND": "fa2", "MAX_LEN": "4096", "ACTION_TOP_P": "0.9"}
        config.apply_defaults(env)
        first = dict(env)
        config.apply_defaults(env)
        self.assertEqual(env, first)
        self.assertEqual((env["ATTENTION_BACKEND"], env["MAX_LEN"], env["ACTION_TOP_P"]),
                         ("fa2", "4096", "0.9"))

    def test_disabling_a_feature_disables_what_depends_on_it(self):
        for value in ("0", "", "none", "None", "false", "FALSE", "off"):
            with self.subTest(draft_vocab=value):
                env = {"DRAFT_VOCAB": value}
                config.apply_defaults(env)
                self.assertTrue(config.is_disabled(env["DRAFT_VOCAB"]))
                self.assertEqual((env["PHASE_ADAPTIVE_DRAFT"], env["MTP_ACTION_GRAMMAR"]), ("0", "0"))
        for value in ("0", "false", "off"):
            with self.subTest(action_grammar=value):
                env = {"ACTION_GRAMMAR": value}
                config.apply_defaults(env)
                self.assertEqual((env["MTP_ACTION_GRAMMAR"], env["GRAMMAR_SPARSE_HEAD"]), ("0", "0"))
        env = {"ACTION_GRAMMAR": "0", "GRAMMAR_SPARSE_HEAD": "1"}
        config.apply_defaults(env)
        self.assertEqual(env["GRAMMAR_SPARSE_HEAD"], "1")

    def test_malformed_values_fail_at_startup(self):
        for name, value in (("MAX_LEN", "lots"), ("ACTION_GRAMMAR", "maybe"),
                            ("ACTION_TOP_P", "nan"), ("REASONING_TEMPERATURE", "inf")):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                config.apply_defaults({name: value})


class GetterTests(unittest.TestCase):
    def test_booleans(self):
        for raw, expected in (("1", True), ("true", True), ("On", True), ("yes", True),
                              ("0", False), ("false", False), ("off", False), ("", False)):
            with self.subTest(raw=raw):
                self.assertIs(config.get_bool("SPEC_DIAG", environ={"SPEC_DIAG": raw}), expected)
        self.assertFalse(config.get_bool("SPEC_DIAG", environ={}))

    def test_hardware_dependent_defaults_must_be_supplied(self):
        self.assertTrue(config.get_bool("VIT_FP8_OPT", True, environ={}))
        self.assertFalse(config.get_bool("VIT_FP8_OPT", True, environ={"VIT_FP8_OPT": "0"}))
        self.assertEqual(config.get_int("SM90_FP8_NSPLIT", 33, environ={}), 33)
        with self.assertRaises(KeyError):
            config.get_bool("VIT_FP8_OPT", environ={})

    def test_numbers(self):
        self.assertEqual(config.get_int("MAX_LEN", environ={}), 131072)
        self.assertEqual(config.get_float("ACTION_TOP_P", environ={"ACTION_TOP_P": "0.5"}), 0.5)
        with self.assertRaisesRegex(ValueError, "MAX_LEN"):
            config.get_int("MAX_LEN", environ={"MAX_LEN": "1e5"})

    def test_undeclared_names_are_rejected(self):
        with self.assertRaisesRegex(KeyError, "not a declared setting"):
            config.get_str("NOT_A_SETTING", environ={})

    def test_snapshot_covers_every_setting(self):
        self.assertEqual(set(config.snapshot({})), set(config.BY_NAME))


class RegistryTests(unittest.TestCase):
    def test_reference_doc_is_generated_from_the_registry(self):
        for lang, filename, flags in (("en", "CONFIGURATION.md", []),
                                      ("zh-CN", "CONFIGURATION.zh-CN.md", ["--lang", "zh-CN"])):
            with self.subTest(lang=lang):
                doc = (ROOT / "docs" / filename).read_text(encoding="utf-8")
                command = " ".join(["python", "-m", "sash.config", *flags])
                self.assertEqual(doc, config.markdown(lang),
                                 f"docs/{filename} is stale; run: {command} > docs/{filename}")
                generated = subprocess.run([sys.executable, "-m", "sash.config", *flags],
                                           cwd=ROOT, capture_output=True, encoding="utf-8", check=True)
                self.assertEqual(doc, generated.stdout)

    def test_settings_are_only_read_through_config(self):
        # Check source copies too, before a Git repository has been created.
        files = sorted(path.relative_to(ROOT).as_posix() for path in
                       [*ROOT.glob("*.py"), *(ROOT / "sash").rglob("*.py")])
        read = re.compile(r"""os\.environ(?:\.get\(|\[)\s*["']([A-Z0-9_]+)["']\s*(?:[,)\]])(?!\s*=[^=])""")
        offenders = []
        for name in files:
            if name == "sash/config.py" or name.startswith("tests/"):
                continue
            text = (ROOT / name).read_text(encoding="utf-8")
            for match in read.finditer(text):
                var = match.group(1)
                # tp2_runtime saves and restores TP_RANK around spawning Rank 1.
                if var in EXTERNAL or (name == "sash/kernels/tp2_runtime.py" and var == "TP_RANK"):
                    continue
                offenders.append(f"{name}: {var}")
        self.assertEqual(offenders, [], "read these through config.get_*()")


class IsDisabledTests(unittest.TestCase):
    def test_is_disabled_recognises_switched_off_paths(self):
        for v in ("0", "", "none", "None", "false", "FALSE", "off", " OFF "):
            self.assertTrue(config.is_disabled(v), f"Expected disabled for {v!r}")
        for v in ("1", "true", "draft_vocab.json", None):
            self.assertFalse(config.is_disabled(v), f"Expected enabled/unset for {v!r}")

    def test_w4_skip_layers_default_and_overrides(self):
        env = {"W4_MLP": "qqq"}
        config.apply_defaults(env)
        self.assertEqual(env["W4_MLP_SKIP_LAYERS"], "1,7,9,11")
        self.assertEqual(config.parse_w4_skip_layers(environ=env), {1, 7, 9, 11})
        for disabled in ("", "none", "NONE", "off"):
            env_off = {"W4_MLP": "qqq", "W4_MLP_SKIP_LAYERS": disabled}
            config.apply_defaults(env_off)
            self.assertEqual(config.parse_w4_skip_layers(environ=env_off), set())
        env_custom = {"W4_MLP": "qqq", "W4_MLP_SKIP_LAYERS": "0, 2, 15"}
        config.apply_defaults(env_custom)
        self.assertEqual(config.parse_w4_skip_layers(environ=env_custom), {0, 2, 15})


if __name__ == "__main__":
    unittest.main()
