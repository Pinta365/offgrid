# offgrid-server

OpenAI-compatible HTTP server for [offgrid](https://github.com/Pinta365/offgrid): local, offline chat,
tool calling, structured output, code completion, embeddings, and image and audio input on top of
llama.cpp (Vulkan or CPU).

```sh
cargo install offgrid-server
offgrid-server --model qwen3-4b.gguf [--fim-model qwen2.5-coder-1.5b.gguf] [--embedding-model embed.gguf] \
               [--mmproj mmproj.gguf] [--port 8080] [--api-key KEY]
```

Point any OpenAI client at `http://127.0.0.1:8080/v1`. Endpoints: `POST /v1/chat/completions` (with SSE
streaming, `reasoning_content` and `tool_calls` deltas), `POST /v1/completions` (raw text, or
fill-in-the-middle with `suffix`), `POST /infill` (llama.cpp's code completion, for editor plugins such as
llama.vscode), `POST /v1/embeddings`, `GET /v1/models`, `GET /health`.

For memory: `--cache-type q8_0` halves the KV cache, and `--n-cpu-moe N` runs a Mixture-of-Experts model
larger than the GPU with its expert weights in RAM. With the `rpc` feature, a model can also use the GPUs
of other machines: run `offgrid-server device --listen 0.0.0.0:50052` on each of them and add
`--remote host:50052` here (trusted networks only: the connection is not authenticated or encrypted).
`offgrid-server route --node host1:8080 --node host2:8080` is a coordinator: one endpoint in front of several
servers, which sends each request to a node serving its model and keeps a conversation on the node that has
it cached.
The prebuilt packages also serve `POST /v1/images/generations` (`--image-diffusion-model` /
`--image-text-encoder` / `--image-vae`); from source that needs the `image` feature and offgrid from git.

Building compiles llama.cpp from source, which needs CMake, a C/C++ compiler and, with the default `vulkan`
feature, the Vulkan headers and `glslc`. Use `--no-default-features` for a CPU-only build. Prebuilt binaries
are attached to the [GitHub releases](https://github.com/Pinta365/offgrid/releases).

`OFFGRID_LOG=debug` shows llama.cpp's own logs; `offgrid-server --help` lists all options.
