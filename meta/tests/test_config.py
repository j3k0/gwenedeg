from __future__ import annotations

from pathlib import Path
import tempfile
import textwrap
import unittest

from gwenedeg_meta.config import ConfigError, load_config


class ConfigTest(unittest.TestCase):
    def write(self, text: str) -> Path:
        directory = tempfile.TemporaryDirectory(prefix="gwenedeg-meta-config-")
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "config.toml"
        path.write_text(textwrap.dedent(text))
        return path

    def test_defaults_and_relative_paths(self) -> None:
        path = self.write("""
            [models.small]
            command = ["./gwenedeg", "serve", "small.gguf"]
        """)
        config = load_config(path)
        self.assertEqual(config.host, "127.0.0.1")
        self.assertEqual(config.port, 8420)
        self.assertEqual(config.models["small"].cwd, path.parent)
        self.assertEqual(config.state_dir, path.parent / ".gwenedeg-meta")
        self.assertEqual(config.drain_timeout, 0)

    def test_repository_example(self) -> None:
        config = load_config(Path(__file__).parents[1] / "example.toml")
        self.assertIn("qwen3-0.6b", config.models)
        self.assertTrue(all(model.command for model in config.models.values()))

    def test_validation(self) -> None:
        bad_configs = [
            "[server]\nport = 70000\n[models.a]\ncommand=['x']",
            "[models.a]\ncommand=[]",
            "[models.a]\ncommand=['x', 2]",
            "[server]\ndefault_model='b'\n[models.a]\ncommand=['x']",
            "[server]\nstartup_timeout=0\n[models.a]\ncommand=['x']",
            "[server]\nstartup_timeout=nan\n[models.a]\ncommand=['x']",
            "[server]\ndefault_model=['a']\n[models.a]\ncommand=['x']",
            "[models.a]\ncommand=['x']\nurl='file:///tmp/socket'",
        ]
        for text in bad_configs:
            with self.subTest(text=text), self.assertRaises(ConfigError):
                load_config(self.write(text))


if __name__ == "__main__":
    unittest.main()
