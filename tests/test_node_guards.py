from __future__ import annotations

import importlib.util
import json
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from packaging.requirements import Requirement


PACKAGE_DIR = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "comfyui_breeze_tts_t8_guard_tests",
    PACKAGE_DIR / "__init__.py",
    submodule_search_locations=[str(PACKAGE_DIR)],
)
package = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = package
SPEC.loader.exec_module(package)
loader = sys.modules[f"{SPEC.name}.loader"]
nodes = sys.modules[f"{SPEC.name}.nodes"]
model_integrity = sys.modules[f"{SPEC.name}.model_integrity"]
compat = sys.modules[f"{SPEC.name}.compat"]


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_safetensors(path: Path, tensor_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps(
        {tensor_name: {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}},
        separators=(",", ":"),
    ).encode("utf-8")
    header += b" " * ((-len(header)) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0")


def _finish_snapshot(root: Path) -> None:
    for relative in model_integrity.REQUIRED_JSON_FILES:
        _write_json(root / relative, {"valid": True})
    _write_safetensors(root / model_integrity.REQUIRED_CODEC_WEIGHTS, "codec.weight")
    _write_safetensors(root / "model-00001-of-00001.safetensors", "model.weight")
    _write_json(
        root / "model.safetensors.index.json",
        {"weight_map": {"model.weight": "model-00001-of-00001.safetensors"}},
    )


class NodeGuardTests(unittest.TestCase):
    def test_transformers_457_and_5x_are_checked_without_declaring_host_packages(self):
        host_versions = {
            "torch": "2.9.1",
            "torchaudio": "2.9.1",
            "torchvision": "0.24.1",
            "tokenizers": "0.22.2",
            "numpy": "2.2.6",
        }

        for version in ("4.57.0", "4.57.3", "5.0.0", "5.16.1", "5.99.0"):
            with self.subTest(version=version):
                versions = {**host_versions, "transformers": version}
                with mock.patch.object(compat.metadata, "version", side_effect=versions.__getitem__):
                    report = compat.check_transformers(raise_on_error=False)
                self.assertTrue(report.supported)
                self.assertEqual(report.transformers, version)
                self.assertEqual(report.host_versions, versions)

        versions = {**host_versions, "transformers": "6.0.0"}
        with mock.patch.object(compat.metadata, "version", side_effect=versions.__getitem__):
            report = compat.check_transformers(raise_on_error=False)
        self.assertFalse(report.supported)

        protected = set(compat.PROTECTED_HOST_PACKAGES)
        requirements = (PACKAGE_DIR / "requirements.txt").read_text(encoding="utf-8")
        declared_requirements = {
            line.split("=", 1)[0].split(">", 1)[0].strip().lower()
            for line in requirements.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        project_text = (PACKAGE_DIR / "pyproject.toml").read_text(encoding="utf-8")
        project_dependencies = project_text.split("dependencies = [", 1)[1].split("]", 1)[0]
        declared_project = {
            item.strip().strip("\"'").split("=", 1)[0].split(">", 1)[0].strip().lower()
            for item in project_dependencies.split(",")
            if item.strip()
        }
        self.assertTrue(declared_requirements.isdisjoint(protected))
        self.assertTrue(declared_project.isdisjoint(protected))
        self.assertFalse((PACKAGE_DIR / "install.py").exists())

    def test_hub_constraints_allow_transformers_457_and_527_hosts(self):
        requirements = (PACKAGE_DIR / "requirements.txt").read_text(encoding="utf-8")
        project = (PACKAGE_DIR / "pyproject.toml").read_text(encoding="utf-8")
        hub = next(line for line in requirements.splitlines() if line.startswith("huggingface_hub"))
        self.assertIn(f'"{hub}"', project)
        spec = Requirement(hub).specifier
        for version in ("0.36.2", "1.33.0", "2.4.0", "2.6.0"):
            with self.subTest(version=version):
                self.assertIn(version, spec)

    def test_local_tokenizer_preserves_breeze_audio_markers(self):
        config = {"audio_token_id": 101, "audio_eos_token_id": 102, "pad_token_id": 0}
        tokenizer = mock.Mock(pad_token_id=0, return_value={"input_ids": [101, 101, 102]})
        with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer) as load:
            self.assertIs(loader._load_tokenizer(Path("snapshot"), config), tokenizer)
        load.assert_called_once_with("snapshot", local_files_only=True, fix_mistral_regex=False)
        tokenizer.assert_called_once_with("<|AUDIO|><|AUDIO|><|audio_eos|>", add_special_tokens=False)

    def test_mismatched_tokenizer_is_rejected_before_building_model(self):
        config = {"audio_token_id": 101, "audio_eos_token_id": 102, "pad_token_id": 0}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _write_json(root / "config.json", config)
            _write_json(root / "model.safetensors.index.json", {})
            with (
                mock.patch.object(loader, "_ACTIVE_BUNDLE", None),
                mock.patch.object(loader, "resolve_model_dir", return_value=(root, "model.safetensors.index.json")),
                mock.patch("transformers.AutoTokenizer.from_pretrained") as load,
                mock.patch.object(loader.native, "build_breeze_model") as build,
            ):
                for ids, pad_id in (([101, 101, 103], 0), ([101, 101, 102], 5), ([1, 2, 1, 2, 102], 0)):
                    with self.subTest(ids=ids, pad_id=pad_id):
                        load.return_value = mock.Mock(pad_token_id=pad_id, return_value={"input_ids": ids})
                        with self.assertRaisesRegex(ValueError, "分词器与 config.json 不匹配"):
                            loader.load_breeze_bundle(loader.BF16_LABEL, "fp32", "cpu", "eager", False)
                build.assert_not_called()

    def test_request_and_settings_contracts_fail_before_model_resume(self):
        audio = {"waveform": torch.zeros(1, 1, 240), "sample_rate": 24_000}
        with self.assertRaisesRegex(ValueError, "text 不能为空"):
            nodes.BreezeT8DesignRequest().build(" ", "清晰自然", 4.0)
        with self.assertRaisesRegex(ValueError, "reference_audio"):
            nodes.BreezeT8CloneRequest().build("测试", {}, "准确逐字稿")
        with self.assertRaisesRegex(ValueError, "reference_text 不能为空"):
            nodes.BreezeT8DirectionRequest().build("测试", audio, "", "语气平静", 4.0)

        valid_settings = {
            "max_new_tokens": 256,
            "temperature": 0.9,
            "top_k": 50,
            "top_p": 1.0,
            "repetition_penalty": 1.1,
            "depth_temperature": 0.9,
            "depth_top_k": 50,
            "depth_top_p": 1.0,
            "seed": 42,
        }
        built, = nodes.BreezeT8GenerationSettings().build(**valid_settings)
        self.assertEqual(built, valid_settings)

        for key in ("temperature", "depth_temperature", "repetition_penalty"):
            invalid = {**valid_settings, key: 0.0}
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, key):
                    nodes.BreezeT8GenerationSettings().build(**invalid)

        invalid_request = {
            "mode": "clone",
            "text": "测试",
            "instruction": "自然",
            "cfg_scale": 1.0,
            "reference_audio": audio,
            "reference_text": "",
        }
        with mock.patch.object(
            loader,
            "ensure_live_bundle",
            side_effect=AssertionError("invalid input must not touch model lifecycle"),
        ):
            with self.assertRaisesRegex(ValueError, "reference_text 不能为空"):
                nodes._generate_audio(SimpleNamespace(), invalid_request, valid_settings)

    def test_partial_snapshot_continues_download_and_is_rechecked(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            partial = base / loader._safe_repo_name(loader.MODEL_REPO_ID)
            _write_json(partial / "config.json", {"partial": True})

            def finish_download(**kwargs):
                self.assertEqual(kwargs["revision"], loader.MODEL_REVISION)
                self.assertEqual(Path(kwargs["local_dir"]), partial)
                _finish_snapshot(partial)
                return str(partial)

            with (
                mock.patch.object(loader, "model_dirs", return_value=[base]),
                mock.patch("huggingface_hub.snapshot_download", side_effect=finish_download) as download,
            ):
                resolved, weights_name = loader.resolve_model_dir(loader.BF16_LABEL, True)
            self.assertEqual(resolved, partial)
            self.assertEqual(weights_name, "model.safetensors.index.json")
            download.assert_called_once()
            self.assertTrue(loader._model_file_report(partial, weights_name).complete)

    def test_reference_duration_rejected_before_codec_encode(self):
        bundle = SimpleNamespace()
        reference = {
            "waveform": torch.zeros(1, 1, 601),
            "sample_rate": 10,
        }
        request = {
            "mode": "clone",
            "text": "test",
            "reference_audio": reference,
            "reference_text": "reference",
            "instruction": "natural",
            "cfg_scale": 1.0,
        }
        settings = {
            "max_new_tokens": 256,
            "temperature": 0.9,
            "top_k": 50,
            "top_p": 1.0,
            "repetition_penalty": 1.1,
            "depth_temperature": 0.9,
            "depth_top_k": 50,
            "depth_top_p": 1.0,
            "seed": 42,
        }
        with (
            mock.patch.object(loader, "ensure_live_bundle", return_value=bundle),
            mock.patch.object(
                nodes.runtime,
                "encode_reference_audio",
                side_effect=AssertionError("codec encode must not run"),
            ),
            ):
            with self.assertRaisesRegex(ValueError, "超过 60 秒上限"):
                nodes._generate_audio(bundle, request, settings)

    def test_cached_bundle_reloads_after_comfy_unload_and_reuses_active_bundle(self):
        load_request = (loader.BF16_LABEL, "auto", "auto", "auto", True, "eager")
        load_key = ("model", "weights", 1, "cuda:0", "bf16", "auto", "eager")
        cached = loader.BreezeBundle(
            model=torch.nn.Module(),
            codec=torch.nn.Module(),
            tokenizer=object(),
            model_dir=Path("model"),
            weights_name="model.safetensors.index.json",
            device=torch.device("cpu"),
            dtype_name="fp32",
            attention="auto",
            load_request=load_request,
            load_key=load_key,
        )
        fresh = loader.BreezeBundle(
            model=torch.nn.Module(),
            codec=torch.nn.Module(),
            tokenizer=object(),
            model_dir=Path("model"),
            weights_name="model.safetensors.index.json",
            device=torch.device("cpu"),
            dtype_name="fp32",
            attention="auto",
            load_request=load_request,
            load_key=load_key,
        )
        previous_bundle = loader._ACTIVE_BUNDLE
        previous_key = loader._ACTIVE_LOAD_KEY

        try:
            loader._ACTIVE_BUNDLE = cached
            loader._ACTIVE_LOAD_KEY = load_key
            with (
                mock.patch.object(loader, "_unregister_from_comfy", return_value=None),
                mock.patch.object(loader, "_empty_accelerator_cache", return_value=None),
            ):
                loader._unload_breeze_bundle_locked(cached, reason="test lowvram unload", hard=True)
            self.assertIsNone(cached.model)
            self.assertIsNone(loader._ACTIVE_BUNDLE)

            def fake_reload(*args):
                self.assertEqual(args, load_request)
                loader._ACTIVE_BUNDLE = fresh
                loader._ACTIVE_LOAD_KEY = load_key
                return fresh

            self.assertTrue(loader.try_begin_generation())
            try:
                with mock.patch.object(loader, "load_breeze_bundle", side_effect=fake_reload) as reload_model:
                    self.assertIs(loader.ensure_live_bundle(cached), fresh)
                    reload_model.assert_called_once_with(*load_request)
                with mock.patch.object(loader, "resume_bundle_to_device", return_value=None) as resume:
                    self.assertIs(loader.ensure_live_bundle(cached), fresh)
                    resume.assert_called_once_with(fresh)
            finally:
                loader.end_generation()
        finally:
            loader._ACTIVE_BUNDLE = previous_bundle
            loader._ACTIVE_LOAD_KEY = previous_key

    def test_generation_uses_bundle_recovered_from_cached_loader_output(self):
        stale = SimpleNamespace(device=torch.device("cpu"))
        live = SimpleNamespace(
            model=object(),
            codec=object(),
            tokenizer=object(),
            device=torch.device("cpu"),
            attention="eager",
        )
        request = {
            "mode": "design",
            "text": "测试",
            "instruction": "自然",
            "cfg_scale": 1.0,
        }
        settings = {
            "max_new_tokens": 256,
            "temperature": 0.9,
            "top_k": 50,
            "top_p": 1.0,
            "repetition_penalty": 1.1,
            "depth_temperature": 0.9,
            "depth_top_k": 50,
            "depth_top_p": 1.0,
            "seed": 42,
        }

        class RecoveredBundleReachedGeneration(Exception):
            pass

        def stop_after_recovery(model, *_args, **_kwargs):
            self.assertIs(model, live.model)
            raise RecoveredBundleReachedGeneration

        with (
            mock.patch.object(loader, "ensure_live_bundle", return_value=live) as ensure,
            mock.patch.object(nodes.runtime, "design_segments", return_value=[]),
            mock.patch.object(nodes.runtime, "design_negative_segments", return_value=[]),
            mock.patch.object(nodes.runtime, "build_generation_batch", side_effect=stop_after_recovery),
        ):
            with self.assertRaises(RecoveredBundleReachedGeneration):
                nodes._generate_audio(stale, request, settings)
        ensure.assert_called_once_with(stale)

    def test_unload_waits_for_generation_lock(self):
        self.assertIs(nodes._GENERATION_LOCK, loader.GENERATION_LOCK)
        called = threading.Event()

        def fake_unload(*_args, **_kwargs):
            called.set()

        nodes._GENERATION_LOCK.acquire()
        try:
            with mock.patch.object(loader, "_unload_breeze_bundle_locked", side_effect=fake_unload):
                worker = threading.Thread(target=loader.unload_breeze_bundle, args=(object(),))
                worker.start()
                time.sleep(0.05)
                self.assertFalse(called.is_set(), "unload crossed the active generation lock")
                nodes._GENERATION_LOCK.release()
                worker.join(timeout=2)
                self.assertFalse(worker.is_alive())
                self.assertTrue(called.is_set())
        finally:
            if nodes._GENERATION_LOCK.locked():
                nodes._GENERATION_LOCK.release()

    def test_same_generation_thread_cannot_unload_bundle(self):
        self.assertTrue(loader.try_begin_generation())
        try:
            with self.assertRaisesRegex(RuntimeError, "正在生成的同一线程"):
                loader.unload_breeze_bundle(object())
        finally:
            loader.end_generation()

    def test_clone_unload_hook_ignores_unrelated_models(self):
        model = object()
        codec = object()
        patcher = SimpleNamespace(model=model)
        bundle = SimpleNamespace(model=model, codec=codec, patchers=[patcher])
        unrelated = SimpleNamespace(model=object())
        self.assertFalse(loader._unload_request_targets_bundle(bundle, (unrelated,), {}))
        self.assertTrue(loader._unload_request_targets_bundle(bundle, (patcher,), {}))
        self.assertTrue(loader._unload_request_targets_bundle(bundle, (SimpleNamespace(model=patcher),), {}))


if __name__ == "__main__":
    unittest.main()
