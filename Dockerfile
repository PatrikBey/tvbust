FROM ubuntu:22.04 AS build

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    gcc \
    g++ \
    make \
    python3 \
    python3-pip \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY code/fast-slow-main code/fast-slow-main

RUN mkdir -p build

RUN gcc -Wall -Wextra -pedantic -std=c99 -msse2 -O3 -ftree-vectorize -ffast-math -funroll-loops -fomit-frame-pointer -m64 -lm \
    code/fast-slow-main/brain-network-models/large-scale-BNM-C/large-scale-BNM-EI-tuning-LRE-FFI-FIC.c \
    -o build/tvbii_large

RUN gcc -Wall -Wextra -pedantic -std=c99 -msse2 -O3 -ftree-vectorize -ffast-math -funroll-loops -fomit-frame-pointer -m64 -lm \
    code/fast-slow-main/brain-network-models/multiscale-BNM-DM-C/multiscale-BNM-DM.c \
    -o build/tvbii_multiscale

FROM ubuntu:22.04 AS runtime

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /workspace/build /workspace/build
COPY --from=build /workspace/code /workspace/code

COPY requirements.txt /workspace/requirements.txt
RUN pip3 install --no-cache-dir -r /workspace/requirements.txt

COPY validation /workspace/validation
COPY Makefile /workspace/Makefile

WORKDIR /workspace

RUN mkdir -p /workspace/output
