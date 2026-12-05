# Pinned to the llama.cpp build this setup was run on. Override with LLAMA_TAG.
ARG LLAMA_TAG=server-cuda-b9038
FROM ghcr.io/ggml-org/llama.cpp:${LLAMA_TAG}

WORKDIR /app

# entrypoint.sh is mounted by compose, so it can be edited without rebuilding.
EXPOSE 8080

ENTRYPOINT ["/entrypoint.sh"]
