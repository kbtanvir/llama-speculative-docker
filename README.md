# llama-speculative-docker

Run Qwen3 30B-A3B on a single 16 GB GPU: llama.cpp in Docker, part of the model offloaded to system RAM, with speculative decoding from a small draft model.

## Measured results

Measured on: Intel i5-11500, RTX 4060 Ti 16 GB, 23 GB RAM. Qwen3 30B-A3B Q4_K_M, 32k context, `--n-cpu-moe 20`, llama.cpp build `b9038`.

These figures come from the server log of one earlier session on this machine. The draft model in that session was `Qwen3.5-0.8B-Q5_K_S`, **not** the Qwen3 0.6B draft that is now the default.

| Request | Tokens generated | Tokens/s | Draft acceptance |
|---|---|---|---|
| 1 | 738 | 14.81 | 65.6% (86 of 131) |
| 2 | 839 | 15.14 | 74.7% (168 of 225) |
| 3 | 177 | 20.22 | 88.0% (22 of 25) |

A fourth request was cancelled before the end and is left out. Request 2 repeated the prompt of request 1.

**No speed-up is claimed:** that session had no run without a draft model to compare against. llama.cpp also warned that the target and draft vocabularies did not match and translated tokens between them. The comparison run is still to be done: run `make bench` to measure both on your machine.

Source: the `llama-server` log of that session.

### Memory in that session

| | GPU | System RAM |
|---|---|---|
| Main model weights | 10.4 GiB | 6.8 GiB (+0.2 GiB CPU buffer) |
| Main model KV cache (32k) | 2.3 GiB | - |
| Draft model weights and KV cache | 0.9 GiB | 0.2 GiB |

## Quick start

You need an NVIDIA GPU, Docker with Compose, the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), `make`, and Python 3 for the benchmark.

### Download the models

About 19.4 GB in total. `make download` runs these two commands, using the Hugging Face CLI (`pip install -U huggingface_hub`):

```bash
hf download bartowski/Qwen_Qwen3-30B-A3B-GGUF Qwen_Qwen3-30B-A3B-Q4_K_M.gguf --local-dir ./models
hf download bartowski/Qwen_Qwen3-0.6B-GGUF Qwen_Qwen3-0.6B-Q8_0.gguf --local-dir ./models
```

| Role | Repository | File | Size |
|---|---|---|---|
| Main | [bartowski/Qwen_Qwen3-30B-A3B-GGUF](https://huggingface.co/bartowski/Qwen_Qwen3-30B-A3B-GGUF) | `Qwen_Qwen3-30B-A3B-Q4_K_M.gguf` | 18.6 GB |
| Draft | [bartowski/Qwen_Qwen3-0.6B-GGUF](https://huggingface.co/bartowski/Qwen_Qwen3-0.6B-GGUF) | `Qwen_Qwen3-0.6B-Q8_0.gguf` | 0.8 GB |

The draft model should share the main model's tokenizer, so pick it from the same model family. Check the startup log: a "vocabs are not compatible" warning means it does not.

A draft with the same tokenizer, such as Qwen3 0.6B, avoids that token translation and may have more guesses accepted. This is a suggestion; it has not been measured here.

### Run

```bash
make up        # build and start; the API listens on http://localhost:8080
make health    # health check and GPU memory use
make logs
make tokens    # last tokens/s and draft acceptance rate
make down
```

```bash
curl http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

### Settings

Override on the command line, or copy `.env.example` to `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `MODELS_DIR` | `./models` | Host folder with the GGUF files |
| `MODEL_NAME`, `QUANT` | `Qwen_Qwen3-30B-A3B`, `Q4_K_M` | Build the file name `<name>-<quant>.gguf` |
| `MODEL_FILE` | from the two above | Set directly for other naming schemes |
| `DRAFT_FILE` | `Qwen_Qwen3-0.6B-Q8_0.gguf` | Empty turns speculative decoding off |
| `CTX` | `32768` | Context size |
| `GPU_LAYERS` | `99` | Layers sent to the GPU |
| `NCMOE` | `20` | Layers whose expert weights stay in system RAM |
| `THREADS` | `6` | CPU threads |
| `DRAFT_MAX`, `DRAFT_MIN` | `16`, `4` | Draft length limits |
| `MEM_LIMIT` | `20g` | Container memory limit |
| `PORT` | `8080` | Local port |
| `EXTRA` | empty | Extra `llama-server` flags |

`make fast` uses 16k context with `NCMOE=15`. `make long` uses 128k context with `NCMOE=38`.

### Benchmark

```bash
make bench              # add RUNS=3 to repeat the prompt set
```

It starts the server without the draft model, runs the prompts in `bench/prompts.json`, restarts with the draft model, runs them again, and prints a table with tokens per second, speed-up and acceptance rate.

## How speculative decoding works

A small draft model guesses the next few tokens. The large model checks all of those guesses together in one pass and keeps the ones it agrees with. It helps only when enough guesses are accepted to repay the cost of running the draft model, so measure it.

## Design decisions

- **Docker:** the CUDA build of llama.cpp comes as an image, so the host needs only the driver and the container toolkit. The image is pinned to the build used here.
- **`--n-cpu-moe`:** the model is a mixture of experts and does not fit in 16 GB with its cache. Keeping the expert weights of some layers in system RAM leaves the rest on the GPU.
- **`--no-mmap --mlock`:** load the weights fully into memory and stop them being swapped out.
- **`--cache-type-k q8_0`:** a smaller key cache saves GPU memory. The value cache stays at `f16`.
- **`--parallel 1`:** one user, so the whole context goes to one request.
- **Local only:** the port is bound to `127.0.0.1`.
- **Fail loudly:** a missing model or draft file stops startup, so a benchmark cannot silently run without the draft.

## Current limits

- The published figures are three requests from one session, with a different draft model from the default, and no baseline.
- The default Qwen3 0.6B draft and the current form of these scripts have not been run end to end with the models.
- NVIDIA only.
- The memory defaults are tuned for 16 GB of GPU memory and 23 GB of RAM. Other machines need a different `NCMOE`.
- No authentication on the API.

## Stack

llama.cpp (`llama-server`, CUDA), Docker Compose, Make, Bash, Python.

## License

MIT
