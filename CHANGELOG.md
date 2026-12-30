# Changelog

## 0.3.9 — 2026-12-30

- Ship the 0.3.8 Dynamic VRAM fix in a GitHub release. Reproduced #4 on ComfyUI `eee59185f` with 0.3.7 and verified all seven castable layer types before and after offloading on ComfyUI 0.45 and 0.50.
- Load the official Gemma tokenizer locally before building the model. Keep the Mistral rewrite disabled and check adjacent audio placeholders, the audio end marker and the padding ID against the checkpoint configuration. See #3 for the warning reported with a different model path.
- Allow Hugging Face Hub 2.x for Transformers 5.27.1 while retaining support for hosts using Hub 0.x and 1.x.
- Document GitHub updates and correct the installation path for Windows Portable. The eight node interfaces are unchanged. The desktop package remains at 0.3.6.

## 0.3.8 — 2026-12-27

- Support Transformers 5.22 and later: map the audio-codec encoder weights to the regrouped Mimi layout and stop assigning its read-only `upsample` / `decoder_transformer` views.
- Support ComfyUI 0.50 dynamic VRAM loading: define the `_combined_linear` and `comfy_force_forward` attributes that its weight casting now reads.
- Restore the audio codec fully even when ComfyUI asks for a smaller VRAM budget. A half-offloaded codec failed reference encoding with mixed CPU/CUDA tensors.
- Add regressions for the codec layout mapping, negative VRAM budgets, and restoring a partially offloaded codec.
- This is a standalone node patch release; the desktop portable distribution remains at 0.3.6.

## 0.3.7 — 2026-09-18

- Fix Issue #2: make T5Gemma2's scaled text embedding and the depth codebook head participate in ComfyUI weight casting, preserving embedding scaling and EOI substitution when weights are offloaded to CPU.
- Restore model and codec together through ComfyUI before every generation, including already registered patchers; request full residency for CUDA Graphs.
- Keep the codec fully resident during inference (its convolutions do not support paging), and rebuild depth graphs if restored weights have new addresses. Align audio-token offset buffers with CUDA token inputs.
- Remove the actual ModelPatcher from ComfyUI's loaded-model registry during unload, rather than incorrectly matching its underlying module.
- Add regressions for CPU/CUDA embedding placement, paging cast/cleanup, embedding math and state-dict compatibility, model registration and graph residency.
- This is a standalone node patch release; the desktop portable distribution remains at 0.3.6.

## 0.3.6 — 2026-09-12

- Align the ComfyUI package version with the desktop Fast All long-prompt patch release; node inference behavior is unchanged from 0.3.5.

## 0.3.5 — 2026-09-12

- Recover a live model automatically when ComfyUI reuses a cached Loader output after low-VRAM or explicit model unloading.
- Persist the exact model load request and resolved load key so repeated generations reuse the rebuilt active bundle instead of rebuilding it again.
- Keep recovery inside the shared generation/lifecycle lock and add regression coverage for unload, cached-output recovery, and resumed generation.

## 0.3.4 — 2026-09-09

- Synchronize the official Voice Clone/Design/Direction routing, including reference-only pure cloning and no implicit clone instruction.
- Reset the seed at the actual sampling boundary, use the semantic backbone dtype for runtime caches, and select the smallest fitting warmed text-encoder graph bucket.
- Add the official batch-4 Fast All warmup buckets and preserve the nested text encoder's independent attention implementation.
- Disable the inapplicable Mistral tokenizer regex repair explicitly and pin the official model documentation/license revision `799624c0` (weights unchanged).
- Surface native BF16 hardware compatibility in desktop diagnostics and retain the hard CUDA device guard.

## 0.3.3 — 2026-09-04

- Synchronize the node package with the Voice Studio categorized vocal-event preset release.
- Voice Studio now hard-verifies its model, audio codec, and streaming runtime share one CUDA device before generation and reports the actual device; ComfyUI node behavior is unchanged.
- Keep all eight node contracts, four workflows, canonical inline-event syntax, and host dependency policy unchanged.

## 0.3.2 — 2026-09-04

- Synchronize the node package with the Voice Studio FlashAttention 2.8.3 release.
- Keep the ComfyUI host dependency policy and existing eight-node API unchanged.

## 0.3.1 — 2026-09-04

- Synchronize the node-package release version with the Voice Studio 0.3.1 distribution.
- Keep the existing eight-node API and workflow behavior unchanged; this is a compatibility/version-contract release for the shared bundle.

## 0.3.0 — 2026-09-04

- Keep the desktop and ComfyUI distribution version contract aligned for the long-form voice-lock, Whisper Large-v3, pronunciation, and spatial-effects desktop release.

## 0.2.9 — 2026-09-03

- Adds the T8star-Aix GitHub, Hugging Face, Bilibili, and YouTube links to the package documentation.
- Keeps all eight node contracts, four frontend workflows, inline vocal events, and `transformers>=4.57,<6` compatibility unchanged.

## 0.2.8 — 2026-09-03

- Aligns the node package version with the desktop release that bundles Whisper Small and improves first-run batch/voice-library interactions.
- Node contracts and the `transformers>=4.57,<6` compatibility policy remain unchanged.

## 0.2.7 — 2026-09-03

- Aligns the node package with Voice Studio 0.2.7 and its complete reference-audio Voice Library 2.1 workflow.
- Keeps all eight node contracts, four frontend workflows, inline vocal events, and `transformers>=4.57,<6` compatibility unchanged.

## 0.2.6 — 2026-09-03

- Shows the canonical Chinese and English inline vocal-event syntax directly on every frontend workflow canvas.
- Adds vocal-event examples and tooltips to Design, Clone, Direction, and Voice Bundle text inputs.
- Adds regression coverage proving event markers are preserved rather than stripped or rewritten.
- Keeps the standalone desktop bundle and the install-only ComfyUI node package clearly separated.

## 0.2.5 — 2026-09-03

- Adds four real ComfyUI frontend workflows with top-level `nodes`, `links`, canvas positions, groups, widgets, preview, and save nodes.
- Keeps the existing `*_api.json` prompt examples, while clearly separating them from drag-and-drop `*_workflow.json` files.
- Adds automated graph/link validation so API-only examples cannot be mistaken for UI workflows again.
- Labels the license, reference-audio, transcript, and `.t8voice.zip` steps directly on the canvas.
- Serializes the current ComfyUI AUDIO outputs on both PreviewAudio and SaveAudio, and documents the expected missing-reference prompt.

## 0.2.4 — 2026-09-03

- Aligns the node bundle with Voice Studio 0.2.4 and its reliable per-line rerun, backfill, and automatic timeline remix workflow.
- Keeps all eight node contracts and the host-owned dependency policy unchanged; compatibility remains `transformers>=4.57,<6`.

## 0.2.3 — 2026-09-01

- Aligns the node bundle with Voice Studio 0.2.3 and its quick-start, performance-recipe, responsive navigation, and global task-feedback release.
- Keeps all eight node contracts and the host-owned Torch/Transformers policy unchanged; compatibility remains `transformers>=4.57,<6`.

## 0.2.2 — 2026-09-01

- Documents a `--no-deps` manual-install path and the exact `comfyui-breeze-tts-T8` folder name so protected ComfyUI packages stay host-owned.
- Validates Request, AUDIO and sampling-setting contracts before resuming the model on GPU; zero temperatures and repetition penalties are no longer accepted.
- Adds regression coverage for Transformers 4.57.x/5.x boundaries and both dependency manifests' protected-package exclusions.

## 0.2.1 — 2026-09-01

- Aligns the distributable node release with Voice Studio 0.2.1 and its hardened project, queue, and voice-bundle workflows.
- Retains eight composable nodes and the host-owned dependency policy for Transformers 4.57.x through 5.x.

## 0.2.0 — 2026-09-01

- Adds an offline `T8 desktop voice bundle` node for verified `.t8voice.zip` files exported by the desktop voice library.
- Converts embedded references directly to standard ComfyUI `AUDIO` without extracting archive data to disk.
- Validates archive paths, Windows case-fold collisions, member counts, sizes, compression ratios and SHA-256 hashes before decode.
- Adds a composable per-line `inherit` / `override` / `neutral` natural-language direction helper; clone overrides retain the reference and route through Direction mode.
- Keeps the host-owned Torch, Transformers, Tokenizers and NumPy policy; compatibility remains `transformers>=4.57,<6`, including tested 4.57.x and 5.x lines.

## 0.1.2 — 2026-09-01

- Validates all required model, tokenizer, codec, index, and indexed shard files before loading, with resumable-download repair guidance.
- Rejects reference audio longer than 60 seconds before codec/GPU encoding.
- Serializes unload operations with generation and limits clone-unload hooks to the Breeze bundle actually being unloaded.
- Adds dependency-free model-integrity tests plus generation/unload guard tests.

## 0.1.1 — 2026-08-31

- Replaces file-descriptor warning suppression with direct CUDA graph cleanup.
- Selects Transformers mask-helper arguments from supported version boundaries without dynamic imports.
- Resolves two informational Registry scanner false positives while preserving Transformers 4.57 and 5.x compatibility.

## 0.1.0 — 2026-08-31

- Initial Comfy Registry release under Publisher ID `t8star`.
- Six composable nodes for model loading, voice design, voice cloning, voice direction, generation settings, and standard ComfyUI `AUDIO` generation.
- Real generation compatibility verified with Transformers 4.57.3 and 5.16.1.
- Includes Design, Clone, and Direction example API workflows.
- Pins the official Breeze TTS 2 model revision and verifies downloaded model files.
