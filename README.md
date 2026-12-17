# pplx-serve

Perplexity's pplx-embed-v2 retrieval models served from a Mac's GPU with MLX:

- **pplx-embed-v2-context-0.6b**: one vector per chunk of a document, chunks read in the context of
  their neighbours; a query path for questions; a vision path that embeds page images into the same
  space as text.
- **pplx-embed-v2-late-0.6b**: one vector per token, for MaxSim rerank and highlighting.

It speaks three dialects: its own endpoints, the OpenAI embeddings API (so any tool with a "custom
OpenAI base URL" field can use it), and Cohere/Jina-style rerank. It can also lease indexing work from
an indexer and send vectors back, so a Mac that is otherwise idle embeds someone's library.

Apple silicon only. Weights are not in the repository: unless local copies are configured, the server
downloads the pinned revisions from Hugging Face on first start (about 3.4 GB) and keeps them in the
Hugging Face cache.

## Running

```sh
nix run github:SolAstrius/pplx-serve            # listens on 127.0.0.1:8711
```

or with uv:

```sh
uv run pplx-serve
```

On nix-darwin, as a launchd agent that starts at login:

```nix
{
  inputs.pplx-serve.url = "github:SolAstrius/pplx-serve";
  # in the darwin configuration's modules:
  imports = [ inputs.pplx-serve.darwinModules.default ];
  services.pplx-serve = {
    enable = true;
    logFile = "/Users/me/Library/Logs/pplx-serve.log";
  };
}
```

The module's options are documented in `nix/darwin-module.nix`; `environment` passes any setting below.

## OpenAI-compatible API

Base URL `http://127.0.0.1:8711/v1`.

`POST /v1/embeddings`. The model is asymmetric: a question and the passage that answers it are encoded
differently, and the model name chooses which:

| model | path | for |
|---|---|---|
| `pplx-embed-v2-context-0.6b` (default) | document | notes, passages, finding similar notes |
| `pplx-embed-v2-context-0.6b-query` | query | questions typed into a search box |

`input_type` (`query`, `search_query`, `document`, `passage`, `search_document`) overrides the name for
clients that can send it. Send bare text: the server adds the model's `[D] `/`[Q] ` prefixes.

`input` is a string or a list of strings, `{"text": …}` and `{"image": …}` items. An image is a data URI
or bare base64 (URLs are not fetched). The vision path cuts it into `image_chunks` horizontal strips
(default 8), a vector each; `embedding` is their mean, and `"return_strips": true` adds every strip's
vector as `strips`.

Vectors are unit-length float32, 1024 dimensions, as JSON numbers or `"encoding_format": "base64"`.
Each text is encoded whole, up to 8192 tokens; longer texts are refused, not cut. Token-id input is
refused, since those ids belong to another tokenizer.

`POST /v1/rerank`: `{"query", "documents", "top_n"?, "return_documents"?}` →
`{"results": [{"index", "relevance_score", "document"?}]}`, best first. The score is the late model's
MaxSim averaged over the query's tokens, the mean of every query token's best cosine in the document:
in [-1, 1], comparable across queries.

`GET /v1/models`.

With `PPLX_API_KEY` set, `/v1/*` requires `Authorization: Bearer <key>`.

## Native API

These carry what the OpenAI shape cannot: int8 vectors exactly as an index stores them, chunk windows,
adapters.

| endpoint | body | returns |
|---|---|---|
| `POST /query` | `{"queries": [str], "task"?}` | `{"embeddings": [[int8 × 1024]]}` |
| `POST /documents` | `{"windows": [[chunk, …]], "model"?}` | a vector per chunk; each window is one document, its chunks read in context |
| `POST /rerank` | `{"query", "passages", "task"?}` | `{"scores", "unread"}`: MaxSim summed over query tokens |
| `POST /highlight` | `{"query", "passages"}` | the passage tokens the query matched, as `[start, end, cosine]` character spans |
| `GET/POST /worker` | `{"enabled"?, "on_battery"?, "battery_floor"?}` | the index worker's power policy and state |
| `GET /health` | | weights in use, context models and adapters |

`task` is `query` (default) or `document`, for a searched text that is itself a passage. Vectors are
`round(tanh(x) · 127)`, the model's own int8 quantization.

## How work is scheduled

MLX ties a model to the thread that created it, so every model call runs on one thread, and work waits
for it by priority: query vectors first, then reranks, highlights, OpenAI documents and images, then the
index worker's windows. Long work is cut into turns of bounded size (a batch of windows, 50 passages of
a rerank, one image), so a search that arrives during a rerank or a book gets its vector within one
turn. Work whose client has disconnected is dropped before its turn. Tokenizing runs off that thread.

The late model keeps the token vectors of the last 4000 passages it read: a passage reranked again
costs nothing.

## Index worker

With `PPLX_INDEXER_URL` set, the server also leases windows of chunks from that indexer's `/work` API,
embeds them at the lowest priority and sends the vectors back (protocol in `pplx_serve/worker.py`). A
lease that is not finished goes back to the indexer's pool, so sleep or a closed lid loses nothing.

The power policy is read before every batch, from `~/.config/pplx-serve/worker.json` or `POST /worker`:
on AC the worker works whenever it is enabled; on battery only with `on_battery`, and never at or below
`battery_floor` percent.

## Settings

| variable | default | |
|---|---|---|
| `PPLX_HOST`, `PPLX_PORT` | `127.0.0.1`, `8711` | listen addresses, comma-separated: each one that is up; one coming up later restarts the process (exit 75) |
| `PPLX_CONTEXT_DIR` | Hugging Face `perplexity-ai/pplx-embed-v2-context-0.6b@91073e9a1fa6` | context weights |
| `PPLX_LATE_DIR` | Hugging Face `Nurymanau/pplx-embed-v2-late-0.6b-MLX@5cb121dd72cb`, `weights/base-fp16` | late weights (MLX) |
| `PPLX_ADAPTERS_DIR` | `adapters` beside the context weights | LoRA adapters of the context model |
| `PPLX_CONTEXT_MODEL` | `perplexity-ai/pplx-embed-v2-context-0.6b@91073e9a1fa6` | the name stored with document vectors |
| `PPLX_API_KEY` | | bearer key for `/v1/*` |
| `PPLX_MAX_PASSAGES` | 512 | largest rerank or highlight request |
| `PPLX_MAX_WINDOWS` | 256 | largest `/documents` request |
| `PPLX_DOC_CACHE` | 4000 | passages whose token vectors are kept (~65 KB each) |
| `PPLX_DOC_BATCH_TOKENS` | 16384 | padded tokens per context-model turn |
| `PPLX_CONTEXT_BATCH_TOKENS` | 4096 | padded tokens per GPU batch of texts within a turn |
| `PPLX_BATCH_TOKENS` | 8192 | padded tokens per late-model batch |
| `PPLX_RERANK_TURN`, `PPLX_TURN_CHARS` | 50, 30000 | passages and characters encoded per rerank turn |
| `PPLX_OPENAI_MAX_TOKENS`, `PPLX_OPENAI_MAX_INPUTS` | 8192, 2048 | limits of `/v1/embeddings` |
| `PPLX_OPENAI_MAX_IMAGE_MB`, `PPLX_IMAGE_MAX_PIXELS` | 20, 1800000 | image size accepted, and the pixels the vision path scales to |
| `PPLX_INDEXER_URL` | | turns the index worker on |
| `PPLX_INDEXER_TOKEN_FILE` | `~/.config/pplx-serve/indexer-token` | its bearer token |
| `PPLX_WORKER_NAME` | host name | |
| `PPLX_WORKER_POLICY_FILE` | `~/.config/pplx-serve/worker.json` | power policy |
| `PPLX_WORKER_ON_BATTERY`, `PPLX_WORKER_BATTERY_FLOOR` | off, 15 | policy defaults |
| `PPLX_WORKER_MAX_WINDOWS`, `PPLX_WORKER_MAX_TOKENS` | 32, 49152 | size of a lease |
| `PPLX_WORKER_MAX_JOB_CHUNKS` | none | documents larger than this are left to other workers; unset or 0 takes any size. Leases are windows, so size costs nothing; the indexer already serves small documents first. A cap with no other worker running leaves big documents in `ready` forever |
| `PPLX_WORKER_IDLE_S` | 60 | wait between asks when there is no work |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | | OTLP/HTTP traces; spans continue the caller's `traceparent` |

## Adapters

A LoRA adapter of the context model is `<name>.safetensors` with `<module>.a`/`<module>.b` pairs and
metadata `base`, `name`, `sha256`. Its full name, `<base>+lora:<name>@<sha256[:12]>`, is what
`/documents` and the worker accept as `model` and what an index stores beside a vector. Merged weights
are kept ready, so switching costs nothing. Texts in Egyptian transliteration go through an adapter
named `egy-translit` when one is loaded (`pplx_serve/egyptian.py` detects them).

## Code

```
pplx_serve/
  config.py      every setting, from the environment
  weights.py     local directories or pinned Hugging Face snapshots
  models.py      the two models and what is computed with them
  gpu.py         the model thread and its priority queue
  runtime.py     the operations endpoints share, cut into GPU turns
  routes.py      native endpoints
  openai_api.py  /v1
  validation.py  request bodies
  worker.py      index worker and power policy
  app.py         assembly, tracing, entry point
  pplx_mlx/      the late model's MLX implementation, vendored (see its NOTICE)
```

```sh
uv run --group dev pytest       # the weight-dependent tests run when the weights are found
uv run --group dev ruff check . && uv run --group dev pyright
```

## Licence

Apache 2.0, see `LICENSE.txt` and `NOTICE`. The vendored `pplx_serve/pplx_mlx` keeps its own licences.
The models are Perplexity AI's, published under MIT.
