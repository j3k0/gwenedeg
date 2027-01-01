from __future__ import annotations

from pathlib import Path
import tempfile
import textwrap
import unittest

from gwenedeg_meta.config import ConfigError, load_config
from gwenedeg_meta.supervisor import ModelSupervisor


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
        self.assertEqual(config.client_max_size, 32 * 1024 * 1024)

    def test_max_body_propagated_to_gwenedeg_serve(self) -> None:
        path = self.write("""
            [server]
            client_max_size = 16777216

            [models.auto]
            command = ["./gwenedeg", "serve", "a.gguf"]

            [models.explicit]
            command = ["./gwenedeg", "serve", "b.gguf", "--max-body", "8388608"]

            [models.other]
            command = ["python3", "fake_backend.py"]
        """)
        config = load_config(path)
        sup = ModelSupervisor(config)
        self.assertEqual(
            sup._backend_model_command(config.models["auto"]),
            ["./gwenedeg", "serve", "a.gguf", "--max-body", "16777216"],
        )
        self.assertEqual(
            sup._backend_model_command(config.models["explicit"]),
            ["./gwenedeg", "serve", "b.gguf", "--max-body", "8388608"],
        )
        self.assertEqual(
            sup._backend_model_command(config.models["other"]),
            ["python3", "fake_backend.py"],
        )

    def test_repository_example(self) -> None:
        config = load_config(Path(__file__).parents[1] / "example.toml")
        self.assertIn("qwen3-0.6b", config.models)
        self.assertTrue(all(model.command for model in config.models.values()))

    def test_context_length_explicit_and_inferred(self) -> None:
        path = self.write("""
            [models.inferred_long]
            command = ["./gwenedeg", "serve", "a.gguf", "--ctx", "98304"]

            [models.inferred_short]
            command = ["./gwenedeg", "serve", "b.gguf", "-c", "32768"]

            [models.explicit]
            command = ["./gwenedeg", "serve", "c.gguf", "--ctx", "4096"]
            context_length = 8192

            [models.none]
            command = ["./gwenedeg", "serve", "d.gguf"]
        """)
        config = load_config(path)
        self.assertEqual(config.models["inferred_long"].context_length, 98304)
        self.assertEqual(config.models["inferred_short"].context_length, 32768)
        self.assertEqual(config.models["explicit"].context_length, 8192)
        self.assertIsNone(config.models["none"].context_length)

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
            "[models.a]\ncommand=['x']\ncontext_length=0",
            "[models.a]\ncommand=['x']\ncontext_length='4096'",
        ]
        for text in bad_configs:
            with self.subTest(text=text), self.assertRaises(ConfigError):
                load_config(self.write(text))


if __name__ == "__main__":
    unittest.main()
