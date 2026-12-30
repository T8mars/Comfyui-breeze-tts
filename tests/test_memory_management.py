from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch


PACKAGE_DIR = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "breeze_memory_tests", PACKAGE_DIR / "__init__.py",
    submodule_search_locations=[str(PACKAGE_DIR)],
)
package = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = package
SPEC.loader.exec_module(package)
loader = sys.modules[f"{SPEC.name}.loader"]
native = sys.modules[f"{SPEC.name}.native"]


class MemoryManagementTests(unittest.TestCase):
    def embedding(self):
        embedding = native.T5Gemma2TextScaledWordEmbedding(
            16, 8, 0, embed_scale=2.5, eoi_token_index=15,
        )
        with torch.no_grad():
            embedding.eoi_embedding.fill_(3.0)
        return embedding

    def test_scaled_embedding_preserves_math_and_state_dict(self):
        embedding = self.embedding()
        ids = torch.tensor([[0, 1, 15, 2]])
        expected = embedding(ids).detach()
        keys = tuple(embedding.state_dict())
        native.convert_modules_for_comfy(embedding)
        native.convert_modules_for_comfy(embedding)
        self.assertTrue(embedding.comfy_cast_weights)
        self.assertEqual(tuple(embedding.state_dict()), keys)
        torch.testing.assert_close(embedding(ids), expected)

    def test_dynamic_vram_cast_attributes_on_all_breeze_layers(self):
        # ComfyUI 0.45 reads _combined_linear even on non-linear layers (#4).
        gemma = sys.modules[native.T5Gemma2TextScaledWordEmbedding.__module__]
        layers = torch.nn.ModuleList([
            self.embedding(), torch.nn.Embedding(16, 8), torch.nn.Linear(8, 8),
            native.BreezeRMSNorm(8), native.Qwen3RMSNorm(8), gemma.T5Gemma2RMSNorm(8),
            native.BreezeCodebooksHead(8, 4, 16),
        ])
        native.convert_modules_for_comfy(layers)
        for layer in layers:
            with self.subTest(layer=type(layer).__name__):
                self.assertTrue(layer.comfy_cast_weights)
                self.assertIsNone(layer._combined_linear)
                self.assertFalse(layer.comfy_force_forward)

    def test_scaled_embedding_uses_comfy_cast_and_cleanup_for_paged_weight(self):
        embedding = self.embedding()
        ids = torch.tensor([[1, 15, 2]])
        expected = embedding(ids).detach()
        native.convert_modules_for_comfy(embedding)
        embedding._v = object()
        cast = mock.Mock(return_value=(embedding.weight.clone(), None, "stream"))
        with mock.patch.object(native, "_cast_bias_weight", cast), mock.patch.object(
            native, "_uncast_bias_weight"
        ) as uncast:
            torch.testing.assert_close(embedding(ids), expected)
        cast.assert_called_once()
        self.assertEqual(cast.call_args.kwargs["device"], ids.device)
        self.assertEqual(cast.call_args.kwargs["dtype"], embedding.weight.dtype)
        uncast.assert_called_once()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_scaled_embedding_with_cpu_weights_and_cuda_tokens(self):
        embedding = self.embedding()
        ids = torch.tensor([[1, 15, 2]])
        expected = embedding(ids).detach().cuda()
        native.convert_modules_for_comfy(embedding)

        def cast(module, **kwargs):
            return module.weight.to(device=kwargs["device"], dtype=kwargs["dtype"]), None, None

        with mock.patch.object(native, "_cast_bias_weight", cast), mock.patch.object(
            native, "_uncast_bias_weight"
        ):
            result = embedding(ids.cuda())
        self.assertEqual(result.device.type, "cuda")
        self.assertEqual(embedding.weight.device.type, "cpu")
        torch.testing.assert_close(result, expected)

    def test_registered_patchers_are_rechecked_after_partial_offload(self):
        patcher = SimpleNamespace(model=object())
        manager = SimpleNamespace(
            current_loaded_models=[SimpleNamespace(model=patcher)], load_models_gpu=mock.Mock()
        )
        with mock.patch.object(loader, "mm", manager):
            loader._register_many_with_comfy([patcher, None])
            loader._register_many_with_comfy([patcher])
        self.assertEqual(manager.load_models_gpu.call_count, 2)
        self.assertEqual(manager.load_models_gpu.call_args.args[0], [patcher])

    @unittest.skipIf(loader._BreezeResidentModelPatcher is None, "ComfyUI required")
    def test_resident_patcher_ignores_negative_vram_budget(self):
        patcher = loader._BreezeResidentModelPatcher.__new__(loader._BreezeResidentModelPatcher)
        with mock.patch.object(loader._BreezeModelPatcher, "partially_load", return_value=0) as load:
            for budget in (-400 * 1024**2, 0, 1024):
                patcher.partially_load("cuda:0", budget)
                self.assertEqual(load.call_args.args, ("cuda:0", 1e32))

    @unittest.skipUnless(
        loader._BreezeResidentModelPatcher is not None and torch.cuda.is_available(),
        "ComfyUI and CUDA required",
    )
    def test_partially_offloaded_codec_is_fully_restored_before_use(self):
        device = torch.device("cuda:0")
        codec = torch.nn.Sequential(*(torch.nn.Conv1d(64, 64, 3, padding=1) for _ in range(16)))
        patcher = loader._BreezeResidentModelPatcher(
            codec, load_device=device, offload_device=torch.device("cpu"),
        )
        patcher.partially_load(device, 1e32)
        # ComfyUI makes room for another model. It also frees a few extra layers
        # as a streaming buffer, so ask for a quarter to keep part of them loaded.
        patcher.partially_unload(torch.device("cpu"), patcher.model_size() // 4)
        self.assertEqual({p.device.type for p in codec.parameters()}, {"cpu", "cuda"})
        # ComfyUI asks for the codec again while VRAM is still tight.
        patcher.partially_load(device, -patcher.model_size() // 2)
        self.assertEqual({p.device.type for p in codec.parameters()}, {"cuda"})
        self.assertEqual(codec(torch.zeros(1, 64, 16, device=device)).shape, (1, 64, 16))
        patcher.detach()

    def test_codec_weight_names_follow_the_installed_mimi_layout(self):
        names = {
            "encoder.encoder.layers.0.conv.weight": "encoder.encoder.encoder_seanet.layers.0.conv.weight",
            "encoder.encoder_transformer.layers.0.mlp.fc1.weight":
                "encoder.encoder.encoder_transformer.layers.0.mlp.fc1.weight",
            "encoder.downsample.conv.weight": "encoder.encoder.downsample.conv.weight",
            "encoder.quantizer.codebook.weight": "encoder.quantizer.codebook.weight",
            "decoder.pre_conv.conv.weight": "decoder.pre_conv.conv.weight",
        }
        flat = SimpleNamespace(encoder=SimpleNamespace(encoder=SimpleNamespace()))
        grouped = SimpleNamespace(encoder=SimpleNamespace(encoder=SimpleNamespace(encoder_seanet=object())))
        for old, new in names.items():
            with self.subTest(name=old):
                self.assertEqual(loader._codec_weight_name(flat, old), old)
                self.assertEqual(loader._codec_weight_name(grouped, old), new)

    def test_unregister_removes_patcher_not_module_from_comfy_registry(self):
        patcher = SimpleNamespace(model=object(), detach=mock.Mock())
        finalizer = mock.Mock()
        loaded = SimpleNamespace(model=patcher, model_finalizer=finalizer)
        unrelated = SimpleNamespace(model=object())
        manager = SimpleNamespace(current_loaded_models=[loaded, unrelated])
        with mock.patch.object(loader, "mm", manager):
            loader._unregister_from_comfy(patcher)
        self.assertEqual(manager.current_loaded_models, [unrelated])
        finalizer.detach.assert_called_once()
        patcher.detach.assert_called_once()

    def test_graph_bundle_requests_full_residency_for_model_and_codec(self):
        patchers = [object(), object()]
        bundle = SimpleNamespace(
            patchers=patchers, decode_mode="cuda_graphs", model=None,
        )
        manager = SimpleNamespace(load_models_gpu=mock.Mock())
        with mock.patch.object(loader, "mm", manager):
            loader.resume_bundle_to_device(bundle)
        manager.load_models_gpu.assert_called_once_with(patchers, force_full_load=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_standalone_cast_handles_offloaded_embedding_without_comfy(self):
        embedding = self.embedding()
        ids = torch.tensor([[1, 15, 2]])
        expected = embedding(ids).detach().cuda()
        native.convert_modules_for_comfy(embedding)
        torch.testing.assert_close(embedding(ids.cuda()), expected)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_codebook_head_casts_cpu_weights_and_cuda_positions(self):
        head = native.BreezeCodebooksHead(8, 4, 16)
        with torch.no_grad():
            head.weight.normal_()
        for positions in (None, torch.tensor([2])):
            with self.subTest(positions=positions):
                states = torch.randn(2, 3 if positions is None else 1, 8)
                indices = range(3) if positions is None else [1]
                expected = torch.stack([
                    torch.nn.functional.linear(states[:, i], head.weight[j].T)
                    for i, j in enumerate(indices)
                ], dim=1).cuda()
                result = head(states.cuda(), positions.cuda() if positions is not None else None)
                torch.testing.assert_close(result, expected)

    def test_graph_weight_reallocation_discards_old_captures(self):
        depth = torch.nn.Linear(8, 8)
        model = SimpleNamespace(depth_decoder=depth, _breeze_depth_runners={"old": object()})
        bundle = SimpleNamespace(
            patchers=[], decode_mode="cuda_graphs", model=model,
            device=torch.device("cpu"), depth_weight_signature=(),
        )
        with mock.patch.object(loader, "_register_many_with_comfy"), mock.patch.object(
            loader, "release_depth_graphs"
        ) as release:
            loader.resume_bundle_to_device(bundle)
            loader.resume_bundle_to_device(bundle)
            release.assert_not_called()
            depth.weight = torch.nn.Parameter(depth.weight.detach().clone())
            loader.resume_bundle_to_device(bundle)
        release.assert_called_once_with(model)
        self.assertEqual(model._breeze_depth_runners, {})
