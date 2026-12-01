# PLAN: Azure OpenAI v1 / Microsoft Foundry support and parity with da-genai-python-utils

Status: all phases implemented (125 tests pass, ruff + pyright clean). Also done beyond the plan:
the LangChain adapter's `_astream` consumes `stream_chat` under `contextlib.aclosing`.

## Goal

The client works against all three endpoint kinds, selected from the endpoint URL:

| Endpoint | Example | SDK client | `api_version` | AAD scope | `parse()` |
|---|---|---|---|---|---|
| Classic Azure OpenAI | `https://<res>.openai.azure.com/` | `AsyncAzureOpenAI` | required | `https://cognitiveservices.azure.com/.default` | yes |
| v1 API (new Foundry) | `https://<res>.openai.azure.com/openai/v1/`, `https://<res>.services.ai.azure.com/openai/v1/` | `AsyncOpenAI(base_url=...)` | not used | `https://ai.azure.com/.default` | yes |
| Legacy Foundry Serverless | `https://<x>.models.ai.azure.com`, `https://<x>.inference.ai.azure.com` | `AsyncOpenAI(base_url=.../v1)` | not used | not supported | no |

Decisions taken:
- Opt into v1 explicitly by the `/openai/v1` URL path; a missing `api_version` is not treated as v1.
- A classic endpoint without `api_version`, or no endpoint at all, raises `ValueError` at construction.
- Keep snake_case structlog event names, streaming, AAD and `batch_embed` (DA removed them).

## Phase 1: Endpoint routing and configuration

- Add keyword-only constructor args `azure_endpoint`, `api_key`, `api_version` (from DA). Args win over
  `AZURE_OPENAI_*` env vars, which win over the deprecated `AZURE_ENDPOINT` / `OPENAI_API_KEY` /
  `OPENAI_API_VERSION` fallbacks. All three route through `_build_client`.
- `_build_client` routes per the table above; `AZURE_USE_AAD=true` on the v1 path passes an async
  bearer-token provider as `api_key`.
- Rename `_is_foundry` to `_is_legacy_serverless` (private), since v1 Foundry supports `parse()`.
- Switch `beta.chat.completions.parse` to the GA `chat.completions.parse`.

Tests:
1. v1 endpoint (both hosts, with/without trailing slash) builds `AsyncOpenAI` with base_url ending `/openai/v1/`, no api_version.
2. v1 endpoint + `AZURE_USE_AAD=true` passes a callable `api_key` built with the `ai.azure.com` scope; `close()` closes the credential.
3. `parse()` works on a v1 endpoint (no `NotImplementedError`).
4. Classic endpoint without api_version raises `ValueError`; no endpoint raises `ValueError`.
5. Constructor args override env vars; partial override keeps env for the rest; env vars used when no args; deprecated fallbacks still used.

## Phase 2: Review fixes

- `stream_chat` closes the underlying stream (`async with stream:`) when the consumer stops early;
  README documents `contextlib.aclosing(...)` so the semaphore slot is released promptly.
- `_rate_limit_delay` drops the `x-ratelimit-reset-requests` fallback (a quota-reset header, not a retry hint).

Tests:
6. Breaking out of `stream_chat` early closes the stream and releases the semaphore under `aclosing`.
7. `x-ratelimit-reset-requests` alone no longer affects the delay.

## Phase 3: Ports from da-genai-python-utils

- `__init__.py`: `except ModuleNotFoundError` so real import bugs in the adapter are not swallowed.
- `langchain_adapter.py`: module-level imports, explicit loop variable names, no banner comments,
  clearer `with_structured_output` docstring for dict schemas.
- `.python-version` (`3.13`).

Tests:
8. `parse(include_usage=True)` returns `(parsed, None)` when the response has no usage.
9. `batch_parse(include_usage=True)` still captures exceptions in place.
10. Adapter structured output: `usage_metadata` is `None` when usage is missing.

## Phase 4: Docs and release

- README: endpoint table, constructor args, streaming `aclosing` note.
- Bump version to `0.2.0` (construction now fails fast on missing config); `uv lock`.
- `uv run task precommits`, `uv run pytest`.
