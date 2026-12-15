# pplx-serve

The two model endpoints search-svc's `index: "v2"` calls, served from a Mac with Apple silicon: both
pplx-embed-v2 models as MLX ports on the GPU.

| endpoint | does | latency on an M1 Max |
|---|---|---|
| `POST /query` `{"queries": [...]}` → `{"embeddings": [[int8 x 1024]]}` | pplx-embed-v2-context-0.6b, the query path, int8 as the model emits it (`round(tanh(x)*127)`, as the stored vectors) | ~30 ms warm |
| `POST /rerank` `{"query", "passages"}` → `{"scores"}` | pplx-embed-v2-late-0.6b MaxSim | ~2.2 s for 80 passages |
| `GET /health` | | |

`/query` and `/rerank` take `"task"`: `"query"` (default, the `[Q] ` prefix) or `"document"`, for a searched
text that is itself a passage: it is encoded as the index's passages were.

## OpenAI-compatible embeddings

`POST /v1/embeddings` and `GET /v1/models`, for anything with a "custom OpenAI base URL" field
(Obsidian plugins, LangChain, LlamaIndex, the openai SDKs): base URL `http://<host>:8711/v1`.

| model | path | for |
|---|---|---|
| `pplx-embed-v2-context-0.6b` (default) | document (`[D] `) | notes, passages, note-to-note similarity |
| `pplx-embed-v2-context-0.6b-query` | query (`[Q] `) | questions typed into a search box |

`input_type` (`query`/`search_query`, `document`/`passage`/`search_document`) overrides the name. Each input
is one chunk encoded whole, up to `PPLX_OPENAI_MAX_TOKENS` (8192); vectors are unit-length floats, 1024
dimensions, `encoding_format` `float` or `base64`. Token-id inputs are refused. With `PPLX_API_KEY` set,
`/v1/*` wants `Authorization: Bearer <key>`. Documents run after searches' reranks and before the index
worker's windows.

All model calls run on one thread: MLX binds its GPU stream to the thread that made it.

Runs as the launchd user agent `ink.astrius.pplx-serve` (nix-darwin flake), bound to the Mac's AWG
mesh address so cluster pods reach it and nothing else does. search-svc treats it as optional: when
it does not answer, v2 searches fall back to BM25.

```sh
PPLX_CONTEXT_DIR=… PPLX_LATE_DIR=… PPLX_HOST=127.0.0.1 PPLX_PORT=8711 uv run python -m pplx_serve.app
uv run --group dev pytest
```

The weights are the MLX conversions in `~/repos/lab/embed-mlx/models/` (the late model's directory
carries its own `code/pplx_mlx` package and NOTICE); the context model's code is the
`pplx-context-mlx` package.
