# Development Log

## 1. Project

- Repository: comfyui_orchestrator
- Upstream: https://github.com/shannonbarrera/comfyui_orchestrator
- Project goal: adapt the existing orchestration application for a practical AI-assisted film/video production workflow.
- Development approach: build on the existing project, reuse mature components, and make limited, verifiable changes. Avoid unnecessary rewrites.

## 2. Git Baseline

- Baseline date: 2026-12-06
- Upstream branch: main
- Baseline commit: c9fd823
- Baseline tag: baseline-before-refactor-2026-12-06
- Current development branch: feature/provider-refactor
- Rule: keep main as the untouched upstream baseline. All project modifications happen on development branches.
- Rule: commit each independently verifiable change. Do not accumulate large, unreviewed modifications.
- Rule: do not rewrite or force-push shared history.

## 3. Architecture Decisions

### LLM Provider

- First version supports local Ollama and one OpenAI-compatible remote provider.
- A common provider interface is used by application modules.
- Planner and Critic can select models independently.
- Both roles may use the same model.
- Writer defaults to reusing the Planner model.
- Runner remains disabled in the first version; retain existing code where practical.
- Provider selection and Base URL are application configuration.
- API keys must not be exposed through the configuration API or committed to Git.
- Do not assume all OpenAI-compatible services implement identical capabilities. Verify model calls, streaming, tool calls, structured output, and image input as applicable.

### Review Workflow

- Human review remains the default.
- Automatic Critic review is not enabled by default.
- Critic functionality and configuration should be available for deliberate use and later testing.
- Do not introduce automatic generation/review/retry loops without explicit validation.

### GPU and ComfyUI

- Local Ollama model loading/unloading and GPU coordination must remain functional.
- Remote LLM mode must not attempt local Ollama model management.
- ComfyUI generation remains a separate GPU workload.
- Office ComfyUI integration and real generation tests are later milestones, not assumed to work yet.

### Scope Control

- Do not expand the first version into multi-provider orchestration, multi-machine ComfyUI scheduling, or complex distributed execution.
- Do not make deployment-specific changes before the application architecture is stable.
- Keep machine-specific settings, virtual environments, model files, and credentials out of Git.

## 4. Milestones

| ID | Scope | Acceptance criteria | Status |
|---|---|---|---|
| M0 | Establish Git baseline | Clean upstream baseline, tag, isolated development branch | Complete |
| M1 | Common Provider interface and configuration | Existing Ollama path remains functional; configuration is safe | Pending |
| M2 | OpenAI-compatible provider | Remote model calls work; unsupported capabilities fail clearly | Pending |
| M3 | Separate Planner and Critic models | Independent model selection; same-model configuration also works | Pending |
| M4 | GPU and pause coordination | Local and remote modes handle pause/resource management correctly | Pending |
| M5 | Settings UI and status reporting | Provider/model settings and connection status are accurate | Pending |
| M6 | Integration and regression tests | Existing workflows and relevant failure cases are tested | Pending |
| M7 | Office ComfyUI integration | Real keyframe/video generation and review workflow tested | Pending |

A milestone is not complete merely because code has been written. Its acceptance criteria must be tested.

## 5. Current Environment and Baseline Tests

- Initial development machine: Windows 11, home test machine.
- Python: 3.13.2.
- Git: 2.49.0.
- Repository working directory on this machine: D:\AI-Test\comfyui_orchestrator
- A local Python virtual environment exists.
- Lightweight application dependencies have been installed.
- Heavy ML dependencies have intentionally not been installed.
- `python -c "import orchestrator.server; print('SERVER IMPORT OK')"` succeeded.
- `python -m orchestrator` started the application successfully.
- Web UI opened successfully.
- Ollama and ComfyUI were not connected during the initial application smoke test.
- No real model generation has been validated yet.
- The upstream project README reports Linux testing; Windows compatibility must be verified rather than assumed.

Machine-specific paths and settings above describe the current test environment only. They must not be treated as portable defaults.

## 6. Work Log

### 2026-12-06

- Cloned the upstream repository.
- Created a lightweight Python environment and installed the minimum dependencies needed to start the application.
- Verified server import and application startup.
- Inspected the existing configuration, Provider call sites, Planner/Critic paths, VRAM management, pause mechanism, and text model registry.
- Agreed on the first-version Provider architecture.
- Established the Git baseline:
  - Commit: c9fd823
  - Tag: baseline-before-refactor-2026-12-06
  - Branch: feature/provider-refactor
- No application source files have been modified for the Provider refactor.

## 7. Current Status

- Current milestone: M0 complete; M1 not started.
- Current branch: feature/provider-refactor
- Current baseline: c9fd823
- Working tree should remain clean until the first implementation change is approved.
- No real LLM or ComfyUI generation test has been completed.

## 8. Next Steps

1. Review the existing application/provider interfaces and finalize the M1 change scope.
2. Implement the common Provider interface while preserving the Ollama adapter.
3. Test local Ollama behavior before proceeding to remote-provider implementation.
4. Update this document after each meaningful development session.

## 9. Session Handover Rules

At the end of each development session, update:

- Current branch and latest commit.
- Completed work and verification results.
- Files changed.
- Known issues and unverified behavior.
- Exact next step.

Never record API keys, passwords, tokens, or other secrets here.
