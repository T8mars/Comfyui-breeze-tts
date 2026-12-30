"""Model loading, download, and ComfyUI/AIMDO memory management for Breeze TTS 2."""

from __future__ import annotations

import atexit
import gc
import importlib.util
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from . import int8
from . import model_integrity
from . import native
from .vendor.codec_config import Qwen3TTSTokenizerV2Config
from .vendor.codec_model import Qwen3TTSTokenizerV2Model

logger = logging.getLogger("BreezeTTS2")

MODEL_FOLDER_NAME = "breeze_tts"
MODEL_REPO_ID = "BreezeBlue/Breeze-TTS-2"
MODEL_REVISION = "799624c0b4a1daa8db6d28bbd9850043c0270734"
HF_ENDPOINT = "https://huggingface.co"

BF16_LABEL = "Official BF16 · BreezeBlue/Breeze-TTS-2"
REPO_CHOICES: dict[str, tuple[str, str]] = {
    BF16_LABEL: (MODEL_REPO_ID, "model.safetensors.index.json"),
}

DTYPE_OPTIONS = ["auto", "bf16", "fp32"]
DEVICE_OPTIONS = ["auto", "cuda", "cpu"]
ATTENTION_OPTIONS = ["auto", "eager", "sdpa", "flash_attention", "sageattention"]
DECODE_MODE_OPTIONS = ["eager", "cuda_graphs"]

# Model lifecycle operations and generation share this lock.  ComfyUI can call
# its unload hooks from worker/management threads, so clearing a live bundle
# must wait until the current inference has finished.
GENERATION_LOCK = threading.Lock()
_GENERATION_STATE_LOCK = threading.Lock()
_GENERATION_OWNER: int | None = None


def try_begin_generation() -> bool:
    """Acquire the shared generation/lifecycle lock without queueing."""

    global _GENERATION_OWNER
    if not GENERATION_LOCK.acquire(blocking=False):
        return False
    with _GENERATION_STATE_LOCK:
        _GENERATION_OWNER = threading.get_ident()
    return True


def end_generation() -> None:
    global _GENERATION_OWNER
    with _GENERATION_STATE_LOCK:
        owner = _GENERATION_OWNER
        if owner != threading.get_ident():
            raise RuntimeError("Breeze TTS 2 generation lock was released by a non-owner thread.")
        _GENERATION_OWNER = None
    GENERATION_LOCK.release()


def generation_owned_by_current_thread() -> bool:
    with _GENERATION_STATE_LOCK:
        return _GENERATION_OWNER == threading.get_ident()

try:
    import folder_paths
except Exception:
    folder_paths = None

try:
    import comfy.model_management as mm
    import comfy.model_patcher as model_patcher

    _ComfyCorePatcher = getattr(model_patcher, "CoreModelPatcher", None)
except Exception:
    mm = None
    model_patcher = None
    _ComfyCorePatcher = None


if model_patcher is not None:
    class _BreezeModelPatcher(model_patcher.ModelPatcher):
        # ModelPatcher.__del__ touches module globals (CallbacksMP) that are
        # already torn down when our long-lived patchers get collected during
        # interpreter shutdown. Detach happens eagerly on unload, so __del__
        # is only a fallback and must never print unraisable teardown noise.
        def __del__(self):
            try:
                super().__del__()
            except Exception:
                pass

    class _BreezeResidentModelPatcher(_BreezeModelPatcher):
        def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
            # The codec has non-castable convolutions; CUDA graphs retain
            # weight addresses. Both require full residency during inference.
            # ComfyUI passes a negative budget when VRAM is tight, which would
            # offload part of the module right before it runs. Freeing VRAM for
            # other models goes through partially_unload and still works.
            return super().partially_load(device_to, 1e32, force_patch_weights=force_patch_weights)

    _DynamicBase = getattr(model_patcher, "ModelPatcherDynamic", None)
    if _DynamicBase is not None:
        class _BreezeModelPatcherDynamic(_DynamicBase):
            def __del__(self):
                try:
                    super().__del__()
                except Exception:
                    pass
    else:
        _BreezeModelPatcherDynamic = None
else:
    _BreezeModelPatcher = None
    _BreezeResidentModelPatcher = None
    _BreezeModelPatcherDynamic = None


def _safe_repo_name(repo_id: str) -> str:
    for ch in "/\\:":
        repo_id = repo_id.replace(ch, "_")
    return repo_id


def model_dirs() -> list[Path]:
    dirs: list[Path] = []
    if folder_paths is not None:
        primary = Path(folder_paths.models_dir) / MODEL_FOLDER_NAME
        for extra in folder_paths.folder_names_and_paths.get(MODEL_FOLDER_NAME, ([], set()))[0]:
            candidate = Path(extra)
            if candidate not in dirs:
                dirs.append(candidate)
        if primary not in dirs:
            dirs.insert(0, primary)
    else:
        dirs.append(Path(__file__).resolve().parent / "models" / MODEL_FOLDER_NAME)
    return dirs


def register_model_folder() -> None:
    if folder_paths is None:
        return
    for base in model_dirs():
        base.mkdir(parents=True, exist_ok=True)
        registered = folder_paths.folder_names_and_paths.get(MODEL_FOLDER_NAME)
        if registered is None or str(base) not in [str(p) for p in registered[0]]:
            folder_paths.add_model_folder_path(MODEL_FOLDER_NAME, str(base))


def _model_file_report(model_dir: Path, weights_name: str) -> model_integrity.ModelIntegrityReport:
    return model_integrity.inspect_model_dir(model_dir, weights_name)


def _has_component_files(model_dir: Path, weights_name: str) -> bool:
    """Compatibility wrapper retained for callers that expect a boolean."""

    return _model_file_report(model_dir, weights_name).complete


def _download_model_files(repo_id: str, weights_name: str, dest: Path) -> None:
    from huggingface_hub import snapshot_download

    logger.info("Downloading official %s at revision %s to %s", repo_id, MODEL_REVISION, dest)
    try:
        snapshot_download(
            repo_id=repo_id,
            revision=MODEL_REVISION,
            local_dir=str(dest),
            endpoint=HF_ENDPOINT,
        )
    except Exception as exc:
        report = _model_file_report(dest, weights_name)
        raise RuntimeError(
            "Breeze TTS 2 模型下载/续传失败。"
            + model_integrity.repair_guidance(report)
            + f" 原始错误: {type(exc).__name__}: {exc}"
        ) from exc

    report = _model_file_report(dest, weights_name)
    if not report.complete:
        raise RuntimeError("下载结束后模型完整性检查仍未通过。" + model_integrity.repair_guidance(report))


def resolve_model_dir(repo_choice: str, download_if_missing: bool) -> tuple[Path, str]:
    repo_id, weights_name = REPO_CHOICES.get(repo_choice, (None, None))
    if repo_id is None:
        raise ValueError(f"Unknown model choice: {repo_choice!r}")
    safe_name = _safe_repo_name(repo_id)
    reports: list[model_integrity.ModelIntegrityReport] = []
    for base in model_dirs():
        candidate = base / safe_name
        report = _model_file_report(candidate, weights_name)
        reports.append(report)
        if report.complete:
            return candidate, weights_name
    # Prefer continuing an existing partial snapshot instead of creating a
    # second copy in the primary model directory.
    partial = next((report.model_dir for report in reports if report.model_dir.exists()), None)
    dest = partial or (model_dirs()[0] / safe_name)
    if not download_if_missing:
        details = " | ".join(
            f"{report.model_dir}: {report.summary()}" for report in reports if report.model_dir.exists()
        )
        if not details:
            details = ", ".join(str(report.model_dir) for report in reports)
        raise FileNotFoundError(
            f"Breeze TTS 2 模型不存在或不完整: {details}。"
            "请启用 T8 模型加载器的 download_if_missing 以从固定 revision 续传，"
            "或按提示补齐对应文件。"
        )
    _download_model_files(repo_id, weights_name, dest)
    return dest, weights_name


def weights_path(model_dir: Path, weights_name: str) -> Path:
    # The official checkpoint is sharded. native.iter_checkpoint_items resolves
    # model.safetensors.index.json when it receives the containing directory.
    return model_dir


# --------------------------------------------------------------------------- #
# Device / dtype / attention resolution
# --------------------------------------------------------------------------- #
def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        if mm is not None:
            return torch.device(mm.get_torch_device())
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was selected but torch.cuda.is_available() is False.")
        # comfy_aimdo's get_devctx(int(index)) needs an explicit index
        return torch.device("cuda", torch.cuda.current_device())
    if device_name == "cpu":
        return torch.device("cpu")
    return torch.device(device_name)


def resolve_dtype_mode(dtype_name: str, device: torch.device) -> str:
    if device.type == "cpu":
        if dtype_name == "bf16":
            logger.warning("bf16 requested on CPU; falling back to fp32.")
        return "fp32"
    if dtype_name == "auto":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return "bf16"
        return "fp32"
    if dtype_name == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 was requested but this GPU does not support it. Use dtype=auto.")
        return "bf16"
    return "fp32"


def resolve_attention(attention: str, device: torch.device, dtype_mode: str) -> str:
    """Returns the transformers attention implementation wired into all submodels.

    sageattention is applied at generation time by patching SDPA (see
    native.attention_runtime), so it maps to the sdpa implementation here.
    """
    flash_usable = (
        importlib.util.find_spec("flash_attn") is not None
        and device.type == "cuda"
        and dtype_mode != "fp32"
    )
    if attention == "auto":
        return "flash_attention_2" if flash_usable else "sdpa"
    if attention == "eager":
        return "eager"
    if attention == "sdpa":
        return "sdpa"
    if attention == "flash_attention":
        if importlib.util.find_spec("flash_attn") is None:
            raise ImportError("flash_attention selected but the flash_attn package is not installed.")
        if dtype_mode == "fp32":
            logger.warning("flash_attention does not support fp32; falling back to sdpa.")
            return "sdpa"
        return "flash_attention_2"
    if attention == "sageattention":
        if importlib.util.find_spec("sageattention") is None:
            raise ImportError("sageattention selected but the sageattention package is not installed.")
        return "sdpa"
    raise ValueError(f"Unknown attention backend: {attention!r}")


# --------------------------------------------------------------------------- #
# ComfyUI / AIMDO memory management
# --------------------------------------------------------------------------- #
def dynamic_vram_active(device: torch.device) -> bool:
    if device.type == "cpu":
        return False
    try:
        import comfy.memory_management

        if not bool(comfy.memory_management.aimdo_enabled):
            return False
        import comfy_aimdo.control
        import comfy_aimdo.host_buffer
        import comfy_aimdo.model_vbar

        return (
            comfy_aimdo.control.lib is not None
            and comfy_aimdo.host_buffer.lib is not None
            and comfy_aimdo.model_vbar.lib is not None
        )
    except Exception:
        return False


def _ensure_writable_device_property(module: nn.Module) -> None:
    cls = type(module)
    device_attr = getattr(cls, "device", None)
    if device_attr is None or not isinstance(device_attr, property) or device_attr.fset is not None:
        return
    if getattr(cls, "_breeze_writable_device", False):
        return

    def get_device(self):
        stored = self.__dict__.get("_breeze_runtime_device")
        if stored is not None:
            return stored
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def set_device(self, value):
        self.__dict__["_breeze_runtime_device"] = (
            value if isinstance(value, torch.device) else torch.device(value)
        )

    new_cls = type(
        cls.__name__,
        (cls,),
        {
            "__module__": cls.__module__,
            "device": property(get_device, set_device),
            "_breeze_writable_device": True,
        },
    )
    module.__class__ = new_cls


def _register_many_with_comfy(patchers: list, *, force_full_load: bool = False) -> None:
    if mm is None:
        return
    # A registered patcher can still have offloaded weights. Let ComfyUI
    # restore residency and protect all requested models from eviction together.
    to_load = [patcher for patcher in patchers if patcher is not None]
    if to_load:
        mm.load_models_gpu(to_load, force_full_load=force_full_load)
        logger.debug("Loaded %d module(s) through ComfyUI memory management.", len(to_load))


def register_runtime_module(module: nn.Module, device: torch.device, *, dynamic: bool | None = None):
    module._breeze_runtime_device = torch.device(device)
    _ensure_writable_device_property(module)
    if _ComfyCorePatcher is None or device.type == "cpu":
        module.to(device)
        return None
    use_dynamic = dynamic_vram_active(device) and dynamic is not False
    if dynamic is False:
        patcher_class = _BreezeResidentModelPatcher
    elif use_dynamic and _BreezeModelPatcherDynamic is not None:
        patcher_class = _BreezeModelPatcherDynamic
    else:
        patcher_class = _BreezeModelPatcher
    patcher = patcher_class(module, load_device=device, offload_device=torch.device("cpu"))
    module.model_loaded_weight_memory = 0
    _register_many_with_comfy([patcher], force_full_load=dynamic is False)
    if not patcher.is_dynamic():
        module.device = torch.device(device)
    return patcher


def _unregister_from_comfy(patcher) -> None:
    if patcher is None or mm is None:
        return
    for loaded in list(mm.current_loaded_models):
        if loaded.model is patcher:
            if getattr(loaded, "model_finalizer", None) is not None:
                loaded.model_finalizer.detach()
            if getattr(loaded, "_patcher_finalizer", None) is not None:
                loaded._patcher_finalizer.detach()
            mm.current_loaded_models.remove(loaded)
    patcher.detach()


def _empty_accelerator_cache() -> None:
    if mm is not None:
        try:
            mm.soft_empty_cache()
            return
        except Exception:
            pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _unload_request_targets_bundle(bundle: "BreezeBundle", args: tuple, kwargs: dict) -> bool:
    """Return whether a ComfyUI clone-unload request targets this bundle.

    ComfyUI also calls ``unload_model_and_clones`` for unrelated image/video
    models while preparing VRAM.  The old unconditional hook could therefore
    tear down Breeze immediately before generation.
    """

    target_ids = {id(bundle.model), id(bundle.codec)}
    for patcher in bundle.patchers:
        target_ids.add(id(patcher))
        target_ids.add(id(getattr(patcher, "model", None)))

    seen: set[int] = set()

    def contains(value, depth: int = 0) -> bool:
        if value is None or depth > 3:
            return False
        value_id = id(value)
        if value_id in target_ids:
            return True
        if value_id in seen:
            return False
        seen.add(value_id)
        if isinstance(value, dict):
            return any(contains(item, depth + 1) for item in value.values())
        if isinstance(value, (list, tuple, set, frozenset)):
            return any(contains(item, depth + 1) for item in value)
        for attribute in ("model", "patcher", "real_model"):
            try:
                nested = getattr(value, attribute, None)
            except Exception:
                continue
            if nested is not None and contains(nested, depth + 1):
                return True
        return False

    return contains(args) or contains(kwargs)


def install_comfy_unload_hook() -> None:
    if mm is None or getattr(mm, "_breeze_tts2_unload_hook_installed", False):
        return
    original_unload_all = mm.unload_all_models

    def unload_all_with_breeze(*args, **kwargs):
        if generation_owned_by_current_thread():
            logger.debug("Ignoring re-entrant ComfyUI unload_all_models during Breeze generation.")
            return None
        bundle = _ACTIVE_BUNDLE
        if bundle is not None:
            unload_breeze_bundle(bundle, reason="ComfyUI unload_all_models")
        return original_unload_all(*args, **kwargs)

    mm.unload_all_models = unload_all_with_breeze
    if hasattr(mm, "unload_model_and_clones"):
        original_unload_clones = mm.unload_model_and_clones

        def unload_clones_with_breeze(*args, **kwargs):
            bundle = _ACTIVE_BUNDLE
            if bundle is not None and _unload_request_targets_bundle(bundle, args, kwargs):
                if generation_owned_by_current_thread():
                    logger.debug("Ignoring re-entrant Breeze clone unload during generation.")
                    return None
                unload_breeze_bundle(bundle, reason="ComfyUI unload_model_and_clones")
            return original_unload_clones(*args, **kwargs)

        mm.unload_model_and_clones = unload_clones_with_breeze
    mm._breeze_tts2_unload_hook_installed = True


# --------------------------------------------------------------------------- #
# Bundle lifecycle
# --------------------------------------------------------------------------- #
@dataclass
class BreezeBundle:
    model: nn.Module | None
    codec: nn.Module | None
    tokenizer: Any | None
    model_dir: Path
    weights_name: str
    device: torch.device
    dtype_name: str
    attention: str
    load_request: tuple[str, str, str, str, bool, str] = field(default_factory=tuple, repr=False)
    load_key: tuple[Any, ...] = field(default_factory=tuple, repr=False)
    decode_mode: str = "eager"
    quantized: bool = False
    patchers: list = field(default_factory=list)
    depth_weight_signature: tuple = field(default_factory=tuple, repr=False)


_ACTIVE_BUNDLE: BreezeBundle | None = None
_ACTIVE_LOAD_KEY: tuple[Any, ...] | None = None


def _bundle_is_live(bundle: BreezeBundle | None) -> bool:
    return bool(
        bundle is not None
        and bundle.model is not None
        and bundle.codec is not None
        and bundle.tokenizer is not None
    )


def _dtype_policy(dtype_mode: str):
    def policy(name: str):
        if name.endswith("weight_scale"):
            return None
        if name in ("lm_head.weight", "depth_decoder.codebooks_head.weight"):
            return torch.float32
        return torch.bfloat16 if dtype_mode == "bf16" else torch.float32

    return policy


_CODEC_ENCODER_PREFIXES = (
    ("encoder.encoder.", "encoder.encoder.encoder_seanet."),
    ("encoder.encoder_transformer.", "encoder.encoder.encoder_transformer."),
    ("encoder.downsample.", "encoder.encoder.downsample."),
)


def _codec_weight_name(codec: nn.Module, name: str) -> str:
    """Map a checkpoint key to the Mimi layout of the installed Transformers.

    Transformers 5.22 groups the encoder parts of MimiModel in a MimiEncoderModel.
    """

    if hasattr(codec.encoder.encoder, "encoder_seanet"):
        for old, new in _CODEC_ENCODER_PREFIXES:
            if name.startswith(old):
                return new + name[len(old):]
    return name


def _build_codec(model_dir: Path) -> Qwen3TTSTokenizerV2Model:
    import json

    codec_path = model_dir / "audio_tokenizer" / "config.json"
    codec_cfg = json.loads(codec_path.read_text(encoding="utf-8"))
    for junk in ("architectures", "transformers_version"):
        codec_cfg.pop(junk, None)
    config = Qwen3TTSTokenizerV2Config(**codec_cfg)
    import accelerate

    with accelerate.init_empty_weights():
        codec = Qwen3TTSTokenizerV2Model(config)
    for name, tensor in native.iter_checkpoint_items(model_dir / "audio_tokenizer"):
        name = _codec_weight_name(codec, name)
        native._set_tensor(codec, name, tensor, None)
    native.materialize_meta_buffers(codec)
    codec.eval()
    for parameter in codec.parameters():
        parameter.requires_grad_(False)
    return codec


def _load_tokenizer(model_dir: Path, config: dict[str, Any]):
    from transformers import AutoTokenizer

    from .runtime import AUDIO_EOS, AUDIO_TAG

    # Breeze uses Gemma's single Split pre-tokenizer. The Mistral rewrite
    # targets a Sequence and must not be applied to this local snapshot.
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True, fix_mistral_regex=False,
    )
    # Reference prompts concatenate one placeholder per frame without spaces.
    # Checking the actual encoding also catches a tokenizer that splits a tag.
    expected = [config.get("audio_token_id")] * 2 + [config.get("audio_eos_token_id")]
    encoded = tokenizer(AUDIO_TAG * 2 + AUDIO_EOS, add_special_tokens=False)["input_ids"]
    if encoded != expected or tokenizer.pad_token_id is None or tokenizer.pad_token_id != config.get("pad_token_id"):
        raise ValueError(
            f"Breeze TTS 2 分词器与 config.json 不匹配（{model_dir}）。"
            f"音频标记 ID 应为 {expected}，实际为 {encoded}；"
            f"pad_token_id 应为 {config.get('pad_token_id')}，实际为 {tokenizer.pad_token_id}。"
            f"请从 {MODEL_REPO_ID} 的同一版本恢复配置和分词器文件。"
        )
    return tokenizer


def load_breeze_bundle(
    repo_choice: str,
    dtype_name: str,
    device_name: str,
    attention_choice: str,
    download_if_missing: bool,
    decode_mode: str = "eager",
) -> BreezeBundle:
    global _ACTIVE_BUNDLE, _ACTIVE_LOAD_KEY

    if decode_mode not in DECODE_MODE_OPTIONS:
        raise ValueError(f"Unknown decode_mode: {decode_mode!r} (expected one of {DECODE_MODE_OPTIONS}).")

    model_dir, weights_name = resolve_model_dir(repo_choice, download_if_missing)
    wfile = weights_path(model_dir, weights_name)
    device = resolve_device(device_name)
    dtype_mode = resolve_dtype_mode(dtype_name, device)
    attn_impl = resolve_attention(attention_choice, device, dtype_mode)
    index_mtime = (model_dir / weights_name).stat().st_mtime_ns
    load_key = (str(model_dir), weights_name, index_mtime, str(device), dtype_mode, attention_choice, decode_mode)

    if _bundle_is_live(_ACTIVE_BUNDLE) and _ACTIVE_LOAD_KEY == load_key:
        resume_bundle_to_device(_ACTIVE_BUNDLE)
        return _ACTIVE_BUNDLE
    if _ACTIVE_BUNDLE is not None:
        if generation_owned_by_current_thread():
            _unload_breeze_bundle_locked(_ACTIVE_BUNDLE, reason="load settings changed", hard=True)
        else:
            unload_breeze_bundle(_ACTIVE_BUNDLE, reason="load settings changed")

    # The T8 distribution intentionally consumes the official BF16 shards.
    # Quantized community mirrors are not silently substituted.
    quant_map = {}
    config_dict = native.read_config(model_dir)
    tokenizer = _load_tokenizer(model_dir, config_dict)
    model = native.build_breeze_model(config_dict, attn_impl)
    if quant_map:
        int8.replace_quantized_linears(model, quant_map)
    native.load_breeze_weights(model, wfile, dtype_policy=_dtype_policy(dtype_mode))
    native.convert_modules_for_comfy(model)
    if dtype_mode == "bf16":
        native.set_runtime_dtype(model.text_encoder, torch.bfloat16)
        native.set_runtime_dtype(model.backbone_model, torch.bfloat16)
        native.set_runtime_dtype(model.embed_text_tokens, torch.bfloat16)
        native.set_runtime_dtype(model.text_encoder_proj, torch.bfloat16)
        native.set_runtime_dtype(model.depth_decoder.model, torch.bfloat16)
        native.set_runtime_dtype(model.depth_decoder.codebooks_head, torch.float32)
        native.set_runtime_dtype(model.lm_head, torch.float32)
    else:
        native.set_runtime_dtype(model, torch.float32)

    codec = _build_codec(model_dir)
    native.convert_modules_for_comfy(codec)
    native.set_runtime_dtype(codec, torch.float32)

    bundle = BreezeBundle(
        model=model,
        codec=codec,
        tokenizer=tokenizer,
        model_dir=Path(model_dir),
        weights_name=weights_name,
        device=device,
        dtype_name=dtype_mode,
        attention=attention_choice,
        load_request=(
            repo_choice,
            dtype_name,
            device_name,
            attention_choice,
            bool(download_if_missing),
            decode_mode,
        ),
        load_key=load_key,
        decode_mode=decode_mode,
        quantized=bool(quant_map),
    )

    patchers = []
    try:
        # cuda_graphs captures weight addresses at compile time, so the model
        # must stay resident: register it non-dynamic (AIMDO paging off). The
        # codec is pinned too: at ~280MB, dynamic paging just re-staged it on
        # every decode, spamming a "prepared for dynamic VRAM" line per
        # multi-speaker turn and adding latency.
        patcher = register_runtime_module(model, device, dynamic=False if decode_mode == "cuda_graphs" else None)
        if patcher is not None:
            patchers.append(patcher)
        patcher = register_runtime_module(codec, device, dynamic=False)
        if patcher is not None:
            patchers.append(patcher)
        bundle.patchers = patchers
        resume_bundle_to_device(bundle)
    except Exception:
        for created in patchers:
            _unregister_from_comfy(created)
        unload_breeze_bundle(bundle, reason="registration failed", hard=True)
        raise

    if bundle.quantized:
        int8.log_int8_banner(model, device)

    _ACTIVE_BUNDLE = bundle
    _ACTIVE_LOAD_KEY = load_key
    install_comfy_unload_hook()
    _empty_accelerator_cache()
    return bundle


def resume_bundle_to_device(bundle: BreezeBundle) -> None:
    _register_many_with_comfy(bundle.patchers, force_full_load=bundle.decode_mode == "cuda_graphs")
    if bundle.decode_mode == "cuda_graphs" and bundle.model is not None:
        tensors = tuple(bundle.model.depth_decoder.parameters()) + tuple(bundle.model.depth_decoder.buffers())
        if bundle.device.type == "cuda" and any(t.device != bundle.device for t in tensors):
            raise RuntimeError("CUDA Graphs 需要深度解码器权重常驻显存。请关闭 --novram 或切换为 Eager 安全模式。")
        signature = tuple((t.device, t.data_ptr(), t.dtype) for t in tensors)
        if bundle.depth_weight_signature and bundle.depth_weight_signature != signature:
            # CUDA graphs retain addresses from the previous weight allocation.
            release_depth_graphs(bundle.model)
            bundle.model._breeze_depth_runners = {}
        bundle.depth_weight_signature = signature


def ensure_live_bundle(bundle: BreezeBundle) -> BreezeBundle:
    """Resolve a cached loader output to a live bundle while generation owns the lifecycle lock."""

    global _ACTIVE_BUNDLE, _ACTIVE_LOAD_KEY

    if not generation_owned_by_current_thread():
        raise RuntimeError("恢复 Breeze TTS 2 模型前必须持有生成锁。")

    if _ACTIVE_BUNDLE is bundle and _bundle_is_live(bundle):
        resume_bundle_to_device(bundle)
        return bundle

    requested_key = tuple(getattr(bundle, "load_key", ()) or ())
    if requested_key and _bundle_is_live(_ACTIVE_BUNDLE) and _ACTIVE_LOAD_KEY == requested_key:
        resume_bundle_to_device(_ACTIVE_BUNDLE)
        return _ACTIVE_BUNDLE

    if _ACTIVE_BUNDLE is None and _bundle_is_live(bundle):
        _ACTIVE_BUNDLE = bundle
        _ACTIVE_LOAD_KEY = requested_key or None
        resume_bundle_to_device(bundle)
        return bundle

    load_request = tuple(getattr(bundle, "load_request", ()) or ())
    if len(load_request) != 6:
        raise RuntimeError(
            "ComfyUI 已卸载 Breeze TTS 2 模型，但缓存的加载信息不完整。"
            "请重新执行 T8 模型加载器节点；更新节点后需重启 ComfyUI。"
        )

    logger.info("Reloading Breeze TTS 2 after ComfyUI released the cached bundle.")
    return load_breeze_bundle(*load_request)


def release_depth_graphs(model: nn.Module | None) -> None:
    """Release optional graph-capture state before unloading the model."""
    if model is None:
        return
    runners = getattr(model, "_breeze_depth_runners", None) or {}
    if not any(r._graph_prefill is not None for r in runners.values()):
        model._breeze_depth_runners = runners
        return
    for runner in runners.values():
        runner._graph_prefill = None
        runner._graph_steps = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    model._breeze_depth_runners = runners


def _release_active_graphs_at_exit() -> None:
    if _ACTIVE_BUNDLE is not None and _ACTIVE_BUNDLE.model is not None:
        try:
            release_depth_graphs(_ACTIVE_BUNDLE.model)
        except Exception:
            pass


atexit.register(_release_active_graphs_at_exit)


def _unload_breeze_bundle_locked(bundle: BreezeBundle | None, reason: str, hard: bool) -> None:
    global _ACTIVE_BUNDLE, _ACTIVE_LOAD_KEY
    if bundle is None:
        return
    logger.info("Unloading Breeze TTS 2 bundle (%s).", reason)
    release_depth_graphs(bundle.model)
    for patcher in bundle.patchers:
        try:
            _unregister_from_comfy(patcher)
        except Exception:
            pass
    bundle.patchers = []
    if hard:
        for module in (bundle.model, bundle.codec):
            if module is None:
                continue
            try:
                if hasattr(module, "dynamic_vbars"):
                    module.dynamic_vbars = {}
                module.to_empty(device=torch.device("meta"))
            except Exception:
                pass
    bundle.model = None
    bundle.codec = None
    bundle.tokenizer = None
    if _ACTIVE_BUNDLE is bundle:
        _ACTIVE_BUNDLE = None
        _ACTIVE_LOAD_KEY = None
    gc.collect()
    _empty_accelerator_cache()


def unload_breeze_bundle(bundle: BreezeBundle | None, reason: str = "unload", hard: bool = True) -> None:
    """Unload a bundle only after any active Breeze generation has completed."""

    if generation_owned_by_current_thread():
        raise RuntimeError("不能在 Breeze TTS 2 正在生成的同一线程中卸载模型。")
    with GENERATION_LOCK:
        _unload_breeze_bundle_locked(bundle, reason, hard)
