# Bailian Strict Free-Tier Routing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add capability-aware Bailian routing that tries only user-confirmed free-tier-only models, switches on exact `AllocationQuota.FreeTierOnly`, and never falls back to paid inference.

**Architecture:** A provider-neutral `FreeTierModelRouter` owns candidate filtering, ordering, exhaustion state, and error classification. Thin `BaseLLM`, `BaseEmbedding`, and OCR adapters delegate actual calls to existing Bailian-compatible transports. Factories opt into the wrappers only when `bailian_free_tier.enabled` is true.

**Tech Stack:** Python 3.11, frozen dataclasses, httpx/OpenAI-compatible APIs, JSON state file with atomic replace, pytest, Ruff.

## Global Constraints

- Platform-side “免费额度用完即停” remains the authoritative cost boundary.
- Public example configuration is `enabled: false` and every candidate is unconfirmed.
- Strict mode calls only `confirmed_free_tier_only: true` candidates that have not expired.
- Exact `403 AllocationQuota.FreeTierOnly` switches candidate; other 403 responses stop.
- 429 follows bounded retry and never marks a model exhausted.
- No API key, prompt body, document body, or image payload may enter logs or exceptions.
- Real API smoke tests are marked `llm` and limited to at most three requests per capability.
- Activate `H:\Learning\postgraduate\0Resume\project\MODULAR-RAG-MCP-SERVER-main\.venv` before every Python command.

---

### Task 1: Free-tier configuration contract

**Files:**
- Modify: `src/core/settings.py`
- Modify: `config/settings.example.yaml`
- Create: `tests/unit/test_bailian_free_tier_settings.py`

**Interfaces:**
- Produces: `FreeTierModelSettings`, `FreeTierCapabilitySettings`, `BailianFreeTierSettings`
- Produces: `Settings.bailian_free_tier: BailianFreeTierSettings`

- [ ] **Step 1: Write failing configuration tests**

```python
def test_free_tier_settings_default_to_disabled_and_unconfirmed():
    settings = load_settings("config/settings.example.yaml")
    assert settings.bailian_free_tier.enabled is False
    assert all(
        not item.confirmed_free_tier_only
        for item in settings.bailian_free_tier.text_generation.models
    )


def test_enabled_strict_mode_requires_confirmed_text_model(tmp_path):
    path = write_settings(
        tmp_path,
        enabled=True,
        strict=True,
        text_models=[{"model": "qwen", "expires_at": "2026-08-20"}],
    )
    with pytest.raises(SettingsError, match="confirmed text_generation"):
        load_settings(path)


def test_free_tier_expiry_requires_timezone(tmp_path):
    path = write_settings(
        tmp_path,
        enabled=True,
        confirmed=True,
        expires_at="2026-08-20T23:59:59",
    )
    with pytest.raises(SettingsError, match="timezone"):
        load_settings(path)
```

- [ ] **Step 2: Verify RED**

Run:

```powershell
python -m pytest tests/unit/test_bailian_free_tier_settings.py -q
```

Expected: collection/import failure because the dataclasses and settings field do not exist.

- [ ] **Step 3: Add frozen dataclasses and parser validation**

Implement these exact public shapes:

```python
@dataclass(frozen=True)
class FreeTierModelSettings:
    model: str
    expires_at: datetime
    confirmed_free_tier_only: bool = False
    dimensions: int | None = None


@dataclass(frozen=True)
class FreeTierCapabilitySettings:
    models: tuple[FreeTierModelSettings, ...] = ()


@dataclass(frozen=True)
class BailianFreeTierSettings:
    enabled: bool = False
    strict: bool = True
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_key: str | None = None
    exhausted_state_path: str = "./data/db/bailian_free_tier_state.json"
    text_generation: FreeTierCapabilitySettings = field(
        default_factory=FreeTierCapabilitySettings
    )
    ocr: FreeTierCapabilitySettings = field(default_factory=FreeTierCapabilitySettings)
    text_embedding: FreeTierCapabilitySettings = field(
        default_factory=FreeTierCapabilitySettings
    )
```

Validation must reject duplicate model names, blank names, naive datetimes, non-positive dimensions, and enabled strict configuration without a confirmed text-generation model.

- [ ] **Step 4: Add the public-safe YAML example**

List all approved model codes and dates from the design document, but keep `enabled: false` and every `confirmed_free_tier_only: false`.

- [ ] **Step 5: Verify GREEN**

Run:

```powershell
python -m pytest tests/unit/test_bailian_free_tier_settings.py tests/unit/test_config_loading.py -q
```

Expected: all tests pass.

- [ ] **Step 6: Commit**

```powershell
git add src/core/settings.py config/settings.example.yaml tests/unit/test_bailian_free_tier_settings.py
git commit -m "feat(bailian): add strict free-tier settings"
```

---

### Task 2: Provider-neutral router and persistent exhaustion state

**Files:**
- Create: `src/libs/model_routing/__init__.py`
- Create: `src/libs/model_routing/free_tier_errors.py`
- Create: `src/libs/model_routing/free_tier_state.py`
- Create: `src/libs/model_routing/free_tier_router.py`
- Create: `tests/unit/test_free_tier_router.py`
- Create: `tests/unit/test_free_tier_state.py`

**Interfaces:**
- Produces: `FreeTierCapability(str, Enum)`
- Produces: `FreeTierCandidate`
- Produces: `ProviderCallError(status_code, error_code, safe_message)`
- Produces: `FreeTierExhaustedError`
- Produces: `FreeTierModelRouter.invoke(capability, operation, trace=None)`
- Produces: `FreeTierStateStore.mark_exhausted(capability, model, reason_code, configured_expires_at) -> None`
- Produces: `FreeTierStateStore.clear_model(capability, model) -> bool`

- [ ] **Step 1: Write failing candidate-selection tests**

```python
def test_router_uses_earliest_confirmed_unexpired_model():
    router = router_with(
        candidate("later", "2026-09-01", confirmed=True),
        candidate("ignored", "2026-08-01", confirmed=False),
        candidate("earlier", "2026-08-20", confirmed=True),
        now="2026-07-29T00:00:00+08:00",
    )
    assert router.invoke(TEXT_GENERATION, lambda model: model) == "earlier"


def test_router_switches_only_on_exact_free_tier_error():
    calls = []
    def operation(model):
        calls.append(model)
        if model == "a":
            raise ProviderCallError(403, "AllocationQuota.FreeTierOnly", "free exhausted")
        return "ok"
    assert router_with(candidate("a"), candidate("b")).invoke(
        TEXT_GENERATION, operation
    ) == "ok"
    assert calls == ["a", "b"]


def test_router_does_not_switch_on_other_403():
    with pytest.raises(ProviderCallError) as error:
        router_with(candidate("a"), candidate("b")).invoke(
            TEXT_GENERATION,
            lambda model: raise_error(403, "Model.AccessDenied"),
        )
    assert error.value.error_code == "Model.AccessDenied"
```

- [ ] **Step 2: Verify router RED**

Run:

```powershell
python -m pytest tests/unit/test_free_tier_router.py -q
```

Expected: import failure for `src.libs.model_routing`.

- [ ] **Step 3: Implement minimal routing core**

Use these signatures:

```python
class FreeTierCapability(str, Enum):
    TEXT_GENERATION = "text_generation"
    OCR = "ocr"
    TEXT_EMBEDDING = "text_embedding"


@dataclass(frozen=True)
class FreeTierCandidate:
    model: str
    expires_at: datetime
    confirmed_free_tier_only: bool
    dimensions: int | None = None


class FreeTierModelRouter:
    def invoke(
        self,
        capability: FreeTierCapability,
        operation: Callable[[str], T],
        trace: Any = None,
    ) -> T:
        candidates = self._eligible_candidates(capability)
        attempted: list[str] = []
        for candidate in candidates:
            attempted.append(candidate.model)
            try:
                return operation(candidate.model)
            except ProviderCallError as error:
                if (
                    error.status_code != 403
                    or error.error_code != "AllocationQuota.FreeTierOnly"
                ):
                    raise
                self.state.mark_exhausted(
                    capability=capability.value,
                    model=candidate.model,
                    reason_code=error.error_code,
                    configured_expires_at=candidate.expires_at.isoformat(),
                )
        raise FreeTierExhaustedError(capability, attempted)
```

Filter unconfirmed, expired, and persisted-exhausted candidates; stable-sort by expiry. Catch only `ProviderCallError(status_code=403, error_code="AllocationQuota.FreeTierOnly", safe_message="free tier exhausted")` for switching.

- [ ] **Step 4: Write failing state tests**

```python
def test_exhausted_state_survives_new_store_instance(tmp_path):
    path = tmp_path / "state.json"
    FreeTierStateStore(path).mark_exhausted(
        capability="text_generation",
        model="qwen-a",
        reason_code="AllocationQuota.FreeTierOnly",
        configured_expires_at="2026-08-20T23:59:59+08:00",
    )
    assert FreeTierStateStore(path).is_exhausted("text_generation", "qwen-a")


def test_clear_model_removes_only_explicit_target(tmp_path):
    store = populated_state(tmp_path, ["a", "b"])
    store.clear_model("text_generation", "a")
    assert not store.is_exhausted("text_generation", "a")
    assert store.is_exhausted("text_generation", "b")
```

- [ ] **Step 5: Verify state RED**

Run:

```powershell
python -m pytest tests/unit/test_free_tier_state.py -q
```

Expected: failure because state methods are absent.

- [ ] **Step 6: Implement atomic state storage**

Write UTF-8 JSON to a sibling `.tmp` file, flush, then use `Path.replace()` for atomic replacement. Never expose a bulk-clear method. On corrupt JSON, log one warning and return an empty state.

- [ ] **Step 7: Verify GREEN**

Run:

```powershell
python -m pytest tests/unit/test_free_tier_router.py tests/unit/test_free_tier_state.py -q
python -m ruff check src/libs/model_routing tests/unit/test_free_tier_router.py tests/unit/test_free_tier_state.py
```

Expected: all tests and Ruff pass.

- [ ] **Step 8: Commit**

```powershell
git add src/libs/model_routing tests/unit/test_free_tier_router.py tests/unit/test_free_tier_state.py
git commit -m "feat(bailian): route confirmed free-tier models"
```

---

### Task 3: Structured Bailian errors and text-generation adapter

**Files:**
- Modify: `src/libs/llm/bailian_llm.py`
- Create: `src/libs/llm/free_tier_llm.py`
- Modify: `src/libs/llm/llm_factory.py`
- Modify: `src/libs/llm/__init__.py`
- Create: `tests/unit/test_bailian_free_tier_llm.py`

**Interfaces:**
- Consumes: `FreeTierModelRouter.invoke`
- Produces: `BailianLLM._call_api(messages, model, temperature, max_tokens) -> dict[str, Any]` with structured `ProviderCallError`
- Produces: `FreeTierLLM.chat(messages, trace=None, **kwargs) -> ChatResponse`

- [ ] **Step 1: Write failing structured-error tests**

```python
def test_bailian_preserves_free_tier_error_code(fake_http_403):
    llm = make_bailian(fake_http_403)
    with pytest.raises(ProviderCallError) as error:
        llm.chat([Message(role="user", content="hello")])
    assert error.value.status_code == 403
    assert error.value.error_code == "AllocationQuota.FreeTierOnly"
    assert "secret-key" not in str(error.value)


def test_free_tier_llm_switches_model_and_returns_actual_model():
    transport = transport_returning(
        {"a": free_tier_403(), "b": chat_response("answer", model="b")}
    )
    response = make_free_tier_llm(["a", "b"], transport).chat(
        [Message(role="user", content="hello")]
    )
    assert response.content == "answer"
    assert response.model == "b"
```

- [ ] **Step 2: Verify RED**

Run:

```powershell
python -m pytest tests/unit/test_bailian_free_tier_llm.py -q
```

Expected: missing adapter and Bailian errors do not preserve status/error code.

- [ ] **Step 3: Implement Bailian HTTP error parsing**

Override the Bailian transport boundary so JSON forms `{"code": "<error-code>"}` and
`{"error": {"code": "<error-code>"}}` become `ProviderCallError`. Preserve existing successful
`ChatResponse` behavior.

- [ ] **Step 4: Implement `FreeTierLLM`**

```python
class FreeTierLLM(BaseLLM):
    def chat(
        self,
        messages: list[Message],
        trace: Any = None,
        **kwargs: Any,
    ) -> ChatResponse:
        return self.router.invoke(
            FreeTierCapability.TEXT_GENERATION,
            lambda model: self.provider_factory(model).chat(messages, trace, **kwargs),
            trace=trace,
        )
```

Provider construction must use `dataclasses.replace(settings.llm, model=model)` through a settings-copy helper rather than mutating frozen settings.

- [ ] **Step 5: Wire the factory**

When `settings.bailian_free_tier.enabled` is true, `LLMFactory.create()` returns `FreeTierLLM`; otherwise execute the unchanged registry path.

- [ ] **Step 6: Verify GREEN and regression**

Run:

```powershell
python -m pytest tests/unit/test_bailian_free_tier_llm.py tests/unit/test_llm_factory.py tests/unit/test_llm_providers_smoke.py -q
```

Expected: all tests pass.

- [ ] **Step 7: Commit**

```powershell
git add src/libs/llm tests/unit/test_bailian_free_tier_llm.py
git commit -m "feat(bailian): add strict free-tier LLM adapter"
```

---

### Task 4: Qwen 3.7 text embedding adapter

**Files:**
- Create: `src/libs/embedding/bailian_text_embedding.py`
- Create: `src/libs/embedding/free_tier_embedding.py`
- Modify: `src/libs/embedding/embedding_factory.py`
- Modify: `src/libs/embedding/__init__.py`
- Create: `tests/unit/test_bailian_text_embedding.py`
- Create: `tests/unit/test_free_tier_embedding.py`

**Interfaces:**
- Produces: `BailianTextEmbedding.embed(texts, text_type="document")`
- Produces: `FreeTierEmbedding(BaseEmbedding)`

- [ ] **Step 1: Write failing transport-contract tests**

```python
def test_qwen_embedding_sends_dimension_and_text_type():
    client = RecordingEmbeddingClient(vectors=[[1.0, 0.0]])
    provider = make_provider(client, model="qwen3.7-text-embedding", dimensions=1024)
    provider.embed(["query"], text_type="query")
    assert client.request == {
        "model": "qwen3.7-text-embedding",
        "input": ["query"],
        "dimensions": 1024,
        "encoding_format": "float",
        "extra_body": {"text_type": "query"},
    }


def test_unconfirmed_embedding_candidate_is_never_called():
    provider = make_strict_embedding(confirmed=False)
    with pytest.raises(FreeTierExhaustedError):
        provider.embed(["document"])
    assert provider.transport_calls == []
```

- [ ] **Step 2: Verify RED**

Run:

```powershell
python -m pytest tests/unit/test_bailian_text_embedding.py tests/unit/test_free_tier_embedding.py -q
```

Expected: import failures.

- [ ] **Step 3: Implement provider and router wrapper**

Use the OpenAI-compatible embeddings endpoint and a maximum batch size of 20 for `qwen3.7-text-embedding`. Accept only dimensions `{256, 512, 768, 1024, 1536, 2048, 2560}`. Forward structured provider errors to the router.

- [ ] **Step 4: Wire `EmbeddingFactory`**

Return `FreeTierEmbedding` only when free-tier routing is enabled and at least one confirmed text-embedding candidate exists. In strict mode with no confirmed embedding candidate, raise `FreeTierConfigurationError` instead of falling back to the configured paid embedding.

- [ ] **Step 5: Verify GREEN**

Run:

```powershell
python -m pytest tests/unit/test_bailian_text_embedding.py tests/unit/test_free_tier_embedding.py tests/unit/test_embedding_factory.py -q
```

Expected: all tests pass.

- [ ] **Step 6: Commit**

```powershell
git add src/libs/embedding tests/unit/test_bailian_text_embedding.py tests/unit/test_free_tier_embedding.py
git commit -m "feat(bailian): add free-tier text embeddings"
```

---

### Task 5: Qwen 3.5 OCR adapter

**Files:**
- Create: `src/libs/parser/bailian_ocr.py`
- Modify: `src/libs/parser/ocr_parser.py`
- Modify: `src/core/settings.py`
- Modify: `config/settings.example.yaml`
- Create: `tests/parser/test_bailian_ocr.py`

**Interfaces:**
- Produces: `BailianOCR.recognize(image_path, prompt=None, trace=None) -> OCRResult`
- Produces: `OCRResult(text, model, usage)`

- [ ] **Step 1: Write failing OCR tests**

```python
def test_ocr_sends_local_image_as_data_url(tmp_path):
    image = write_png(tmp_path / "page.png")
    transport = RecordingChatTransport(response=ocr_response("invoice"))
    result = make_ocr(transport).recognize(image)
    content = transport.payload["messages"][0]["content"]
    assert content[0]["type"] == "image_url"
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert result.text == "invoice"


def test_ocr_switches_after_exact_free_tier_403(tmp_path):
    result = make_routed_ocr(
        {"qwen3.5-ocr-a": free_tier_403(), "qwen3.5-ocr": ocr_response("ok")}
    ).recognize(write_png(tmp_path / "page.png"))
    assert result.model == "qwen3.5-ocr"
```

- [ ] **Step 2: Verify RED**

Run:

```powershell
python -m pytest tests/parser/test_bailian_ocr.py -q
```

Expected: import failure.

- [ ] **Step 3: Implement OpenAI-compatible OCR**

POST to `{base_url}/chat/completions` with model, one user message, Base64 data URL, and the default prompt “Please output only the text content from the image without any additional descriptions or formatting”. Route through `FreeTierCapability.OCR`.

- [ ] **Step 4: Integrate as explicit OCR backend**

Keep Tesseract as the existing local backend. Select Bailian OCR only through a new parser option `backend: "bailian_free_tier"`; strict failure must not silently fall back to a paid vision LLM.

- [ ] **Step 5: Verify GREEN**

Run:

```powershell
python -m pytest tests/parser/test_bailian_ocr.py tests/parser/test_ocr_fallback.py -q
```

Expected: all tests pass.

- [ ] **Step 6: Commit**

```powershell
git add src/libs/parser/bailian_ocr.py src/libs/parser/ocr_parser.py tests/parser/test_bailian_ocr.py
git commit -m "feat(bailian): add strict free-tier OCR"
```

---

### Task 6: Trace, operator command, private configuration, and docs

**Files:**
- Create: `scripts/manage_free_tier_state.py`
- Create: `docs/BAILIAN_FREE_TIER.md`
- Modify: `README.md`
- Modify: `config/settings.example.yaml`
- Modify: local ignored `config/settings.yaml` only if it already exists
- Create: `tests/unit/test_manage_free_tier_state.py`

**Interfaces:**
- Produces: `python scripts/manage_free_tier_state.py status`
- Produces: `python scripts/manage_free_tier_state.py clear --capability NAME --model CODE`

- [ ] **Step 1: Write failing CLI tests**

```python
def test_clear_requires_exact_capability_and_model(tmp_path):
    result = run_cli(["clear", "--state", str(tmp_path / "state.json")])
    assert result.returncode == 2


def test_clear_removes_one_model_only(tmp_path):
    state = populated_state(tmp_path, ["a", "b"])
    result = run_cli([
        "clear", "--state", str(state),
        "--capability", "text_generation", "--model", "a",
    ])
    assert result.returncode == 0
    assert remaining_models(state) == ["b"]
```

- [ ] **Step 2: Verify RED**

Run:

```powershell
python -m pytest tests/unit/test_manage_free_tier_state.py -q
```

Expected: script missing.

- [ ] **Step 3: Implement exact-target CLI and Trace metadata**

The CLI exposes status and single-model clear only. Router Trace metadata contains selected model, attempted model codes, switch count/reason, and usage totals; it never contains request content or API keys.

- [ ] **Step 4: Write operator documentation**

Document:

- manual console switch requirement;
- China mainland endpoint/workspace requirement;
- confirmed allowlist workflow;
- exact 403 behavior;
- how to clear one persisted exhausted state;
- why unsupported vision/rerank models are excluded;
- maximum three-request smoke commands.

- [ ] **Step 5: Apply the user's private confirmations**

If `config/settings.yaml` exists and is ignored, set text-generation candidates and `qwen3.5-ocr` to confirmed, keep `qwen3.7-text-embedding` and both Flash models unconfirmed. Never create or commit an API key.

- [ ] **Step 6: Run offline verification**

Run:

```powershell
python -m pytest tests/unit/test_bailian_free_tier_settings.py tests/unit/test_free_tier_router.py tests/unit/test_free_tier_state.py tests/unit/test_bailian_free_tier_llm.py tests/unit/test_bailian_text_embedding.py tests/unit/test_free_tier_embedding.py tests/parser/test_bailian_ocr.py tests/unit/test_manage_free_tier_state.py -q
python -m ruff check src/libs/model_routing src/libs/llm/free_tier_llm.py src/libs/embedding/bailian_text_embedding.py src/libs/embedding/free_tier_embedding.py src/libs/parser/bailian_ocr.py scripts/manage_free_tier_state.py
```

Expected: all tests and Ruff pass.

- [ ] **Step 7: Run at most three real text-generation requests**

Run a marked smoke test against the earliest confirmed text model. Force the first provider to a mocked exact quota 403 and permit only one real fallback request. Do not run real embedding until the user confirms its platform switch.

- [ ] **Step 8: Commit**

```powershell
git add scripts/manage_free_tier_state.py docs/BAILIAN_FREE_TIER.md README.md config/settings.example.yaml tests/unit/test_manage_free_tier_state.py
git commit -m "docs(bailian): document free-tier-only operations"
```
