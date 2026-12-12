FROM python:3.12-slim-bookworm

ARG LEAN_TOOLCHAIN="leanprover/lean4:stable"
ARG SLA_VERSION="1.6.2"
ARG QUAGROUP_VERSION="1.8.4"
ARG TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    ELAN_HOME=/opt/elan \
    PATH="/opt/elan/bin:${PATH}"

# 1. System dependencies + GAP core + standard GAP packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    tar \
    gap \
    gap-core \
    gap-gapdoc \
    gap-libs \
    libpq5 \
    && rm -rf /var/lib/apt/lists/*

# 2. Install GAP QuaGroup + SLA (Simple Lie Algebras) packages & verify LoadPackage("sla")
RUN mkdir -p /usr/share/gap/pkg/quagroup /usr/share/gap/pkg/sla \
    && curl -fsSL "https://github.com/gap-packages/quagroup/releases/download/v${QUAGROUP_VERSION}/quagroup-${QUAGROUP_VERSION}.tar.gz" \
       | tar -xz --strip-components=1 -C /usr/share/gap/pkg/quagroup \
    && curl -fsSL "https://github.com/gap-packages/sla/releases/download/v${SLA_VERSION}/sla-${SLA_VERSION}.tar.gz" \
       | tar -xz --strip-components=1 -C /usr/share/gap/pkg/sla \
    && gap -q -b --norepl -c 'if LoadPackage("sla") <> true then QuitGap(1); fi; QuitGap(0);'

# 3. Install Lean 4 via elan into shared /opt/elan
RUN curl -fsSL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
    | sh -s -- -y --no-modify-path --default-toolchain "${LEAN_TOOLCHAIN}" \
    && lean --version

# 4. Install Python package (switch TORCH_INDEX_URL to cu124/cu128 for GPU builds)
WORKDIR /app
COPY pyproject.toml README.md* ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --extra-index-url "${TORCH_INDEX_URL}" ".[postgres,parquet]"

# Non-root runtime user with write access to /data/blobs
RUN useradd -m -u 1000 blackboard \
    && mkdir -p /data/blobs \
    && chown -R blackboard:blackboard /data/blobs /app

USER blackboard
ENTRYPOINT ["intertwiner"]
CMD ["--help"]

