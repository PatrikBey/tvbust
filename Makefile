CC = gcc
CFLAGS = -Wall -Wextra -pedantic -std=c99 -msse2 -O3 -ftree-vectorize -ffast-math -funroll-loops -fomit-frame-pointer -m64
LDFLAGS = -lm

BUILD_DIR = build
CODE_DIR = code/fast-slow-main/brain-network-models

all: $(BUILD_DIR)/tvbii_large $(BUILD_DIR)/tvbii_multiscale

$(BUILD_DIR)/tvbii_large: $(CODE_DIR)/large-scale-BNM-C/large-scale-BNM-EI-tuning-LRE-FFI-FIC.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/tvbii_multiscale: $(CODE_DIR)/multiscale-BNM-DM-C/multiscale-BNM-DM.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

.PHONY: build-docker
build-docker:
	docker compose build

.PHONY: run-docker
run-docker:
	docker compose run --rm tvbust-validation

.PHONY: clean
clean:
	rm -rf $(BUILD_DIR)
