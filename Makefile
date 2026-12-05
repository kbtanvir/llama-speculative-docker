# Every variable can be overridden on the command line (make up CTX=16384)
# or set in .env (see .env.example).
-include .env

COMPOSE := docker compose

MODELS_DIR ?= ./models
MODEL_NAME ?= Qwen_Qwen3-30B-A3B
QUANT      ?= Q4_K_M
MODEL_FILE ?= $(MODEL_NAME)-$(QUANT).gguf
# set DRAFT_FILE= (empty) to run without speculative decoding
DRAFT_FILE ?= Qwen_Qwen3-0.6B-Q8_0.gguf
CTX        ?= 32768
GPU_LAYERS ?= 99
NCMOE      ?= 20
THREADS    ?= 6
CACHE_K    ?= q8_0
CACHE_V    ?= f16
BATCH      ?= 2048
UBATCH     ?= 512
DRAFT_MAX  ?= 16
DRAFT_MIN  ?= 4
EXTRA      ?=
PORT       ?= 8080
MEM_LIMIT  ?= 20g
LLAMA_TAG  ?= server-cuda-b9038

export MODELS_DIR MODEL_NAME QUANT MODEL_FILE DRAFT_FILE CTX GPU_LAYERS NCMOE \
       THREADS CACHE_K CACHE_V BATCH UBATCH DRAFT_MAX DRAFT_MIN EXTRA PORT \
       MEM_LIMIT LLAMA_TAG

MODEL_REPO := bartowski/Qwen_Qwen3-30B-A3B-GGUF
DRAFT_REPO := bartowski/Qwen_Qwen3-0.6B-GGUF

.PHONY: help download build up down restart logs health tokens bench fast long

help:
	@echo "targets: download build up down restart logs health tokens bench fast long"

download:
	hf download $(MODEL_REPO) Qwen_Qwen3-30B-A3B-Q4_K_M.gguf --local-dir $(MODELS_DIR)
	hf download $(DRAFT_REPO) Qwen_Qwen3-0.6B-Q8_0.gguf --local-dir $(MODELS_DIR)

build:
	$(COMPOSE) build

up:
	$(COMPOSE) up -d --build --force-recreate

down:
	$(COMPOSE) down

restart: down up

logs:
	$(COMPOSE) logs -f --tail 100 llama

health:
	@curl -sf http://localhost:$(PORT)/health && echo
	@nvidia-smi --query-gpu=memory.used,memory.total --format=csv

# last eval tokens/s and draft acceptance rate from the server log
tokens:
	@$(COMPOSE) logs --tail 200 llama 2>&1 | grep -E "eval time|acceptance" | tail -6

# runs the same prompts without and with the draft model, then stops the server
bench:
	python3 bench/run.py

fast:
	$(MAKE) up CTX=16384 NCMOE=15

long:
	$(MAKE) up CTX=131072 NCMOE=38
