# VoiceGuard - one-command entry points.
#   make run                     build image + audit 5,000 sample calls + evaluate (offline, < 3 min)
#   make run INPUT=path/file     audit YOUR data (json/jsonl/csv/txt or a directory)
#   make test                    full test suite inside the container
#   make bench                   throughput benchmark (20k calls)
#   make validate                5 seeds x 2,000 unseen calls: mean ± sd, 95% CIs, calibration chart
#   make stress                  scale / dirty data / long calls / retry storm / batching, invariants re-checked
#   make serve                   start the web app (upload your data, review, retrain) at http://localhost:8765
#   make logs / make stop        follow the web app's logs / stop it
#   make local-run / local-test  same without Docker (Python 3.11 + requirements.lock)

IMAGE   ?= voiceguard:1.0.0
OUT     ?= $(CURDIR)/out
N       ?= 5000
MAPPING ?=
JUDGE   ?= none
PY      ?= python3

ifneq ($(strip $(INPUT)),)
  INPUT_ABS  := $(abspath $(INPUT))
  INPUT_DIR  := $(if $(wildcard $(INPUT_ABS)/.),$(INPUT_ABS),$(dir $(INPUT_ABS)))
  INPUT_NAME := $(if $(wildcard $(INPUT_ABS)/.),,$(notdir $(INPUT_ABS)))
  INPUT_ARGS := -v "$(INPUT_DIR):/input:ro"
  RUN_ARGS   := demo --input /input/$(INPUT_NAME) --out /app/out
else
  INPUT_ARGS :=
  RUN_ARGS   := demo --n $(N) --out /app/out
endif
ifneq ($(strip $(MAPPING)),)
  RUN_ARGS += --mapping /app/$(MAPPING)
endif

.PHONY: run build test bench validate stress serve stop logs local-run local-serve local-test train clean

run: build
	@mkdir -p "$(OUT)"
	docker run --rm --network none -v "$(OUT):/app/out" $(INPUT_ARGS) $(IMAGE) $(RUN_ARGS)

build:
	docker build -t $(IMAGE) .

test: build
	docker run --rm --network none --entrypoint python $(IMAGE) -m pytest -q tests

bench: build
	@mkdir -p "$(OUT)"
	docker run --rm --network none -v "$(OUT):/app/out" $(IMAGE) bench --n 20000 --out /app/out

validate: build
	@mkdir -p "$(OUT)"
	docker run --rm --network none -v "$(OUT):/app/out" $(IMAGE) validate --out /app/out

stress: build
	@mkdir -p "$(OUT)"
	docker run --rm --network none -v "$(OUT):/app/out" $(IMAGE) stress --out /app/out

serve: build
	@mkdir -p "$(CURDIR)/runs"
	-@docker rm -f voiceguard >/dev/null 2>&1
	docker run -d --name voiceguard --restart unless-stopped -p 8765:8765 -v "$(CURDIR)/runs:/app/runs" $(IMAGE) serve
	@echo "VoiceGuard is running at http://localhost:8765   (make logs | make stop)"

stop:
	docker stop voiceguard && docker rm voiceguard

logs:
	docker logs -f voiceguard

# ---- without Docker -------------------------------------------------------
local-run:
	PYTHONPATH=src $(PY) -m voiceguard demo --n $(N) --out "$(OUT)" $(if $(INPUT),--input "$(INPUT)") $(if $(MAPPING),--mapping "$(MAPPING)") --judge $(JUDGE)

local-serve:
	PYTHONPATH=src $(PY) -m voiceguard serve --runs runs

local-test:
	PYTHONPATH=src $(PY) -m pytest -q tests

train:
	PYTHONPATH=src $(PY) -m voiceguard train

clean:
	rm -rf out artifacts .pytest_cache
