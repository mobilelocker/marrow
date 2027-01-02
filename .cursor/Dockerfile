FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV BLOOD_VERSION=0.0.30
ENV BLOOD_SHA256=634709a5df3dcea0b6922ad6d48c426cfe92987f1457c4a13e678ab4915cf1ab
ENV CUDA_HOME=/usr/local/cuda-12.8
ENV CUDA_PATH=/usr/local/cuda-12.8
ENV MARROW_MODEL_CACHE=/opt/marrow/models
ENV MARROW_ORACLE_VENV=/opt/marrow/oracle-venv
ENV MARROW_ORACLE_PYTHON=/opt/marrow/oracle-venv/bin/python
ENV HERON_PT=/opt/marrow/models/heron/pt
ENV HERON_ONNX=/opt/marrow/models/heron/model.onnx
ENV TABLEFORMER_DIR=/opt/marrow/models/tableformer
ENV TABLEFORMER_WEIGHTS=/opt/marrow/models/tableformer/tableformer_accurate.safetensors
ENV TABLEFORMER_CONFIG=/opt/marrow/models/tableformer/tm_config.json
ENV PPOCR_DET=/opt/marrow/models/ppocr/ch_PP-OCRv4_det_infer.onnx
ENV PPOCR_CLS=/opt/marrow/models/ppocr/ch_ppocr_mobile_v2.0_cls_infer.onnx
ENV PPOCR_REC=/opt/marrow/models/ppocr/en_PP-OCRv4_rec_infer.onnx
ENV PPOCR_DICT=/opt/marrow/models/ppocr/en_dict.txt
ENV MINILM_MODEL=/opt/marrow/models/minilm
ENV HF_HOME=/opt/marrow/models/hf
ENV SENTENCE_TRANSFORMERS_HOME=/opt/marrow/models/minilm
ENV CUDA_VISIBLE_DEVICES=
ENV MARROW_CPU_ONLY=1
ENV PATH=/usr/local/cuda-12.8/bin:/opt/blood/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        clang-18 \
        curl \
        git \
        llvm-18 \
        make \
        python3 \
        python3-pip \
        python3-venv \
        wget \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/clang-18 /usr/local/bin/clang \
    && ln -sf /usr/bin/llc-18 /usr/local/bin/llc \
    && ln -sf /usr/bin/opt-18 /usr/local/bin/opt

RUN curl -fsSL "https://github.com/anomalyco/blood/releases/download/v${BLOOD_VERSION}/blood-${BLOOD_VERSION}-linux-x86_64.tar.gz" \
        -o /tmp/blood.tar.gz \
    && echo "${BLOOD_SHA256}  /tmp/blood.tar.gz" | sha256sum -c - \
    && mkdir -p /opt/blood \
    && tar -xzf /tmp/blood.tar.gz -C /opt/blood \
    && BLOOD_BIN="$(find /opt/blood -type f -name blood | head -n 1)" \
    && chmod +x "$BLOOD_BIN" \
    && mkdir -p /opt/blood/bin \
    && ln -sf "$BLOOD_BIN" /opt/blood/bin/blood \
    && ln -sf "$BLOOD_BIN" /usr/local/bin/blood \
    && rm -f /tmp/blood.tar.gz

RUN curl -fsSL "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb" \
        -o /tmp/cuda-keyring.deb \
    && dpkg -i /tmp/cuda-keyring.deb \
    && rm -f /tmp/cuda-keyring.deb \
    && apt-get update \
    && apt-get install -y --no-install-recommends cuda-compiler-12-8 cuda-cudart-dev-12-8 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/local/cuda-12.8 /usr/local/cuda \
    && ln -sf /usr/local/cuda-12.8/bin/nvcc /usr/local/bin/nvcc \
    && ln -sf /usr/local/cuda-12.8/bin/ptxas /usr/local/bin/ptxas \
    && ln -sf /usr/local/cuda-12.8/bin/fatbinary /usr/local/bin/fatbinary \
    && nvcc --version

RUN curl -fsSL "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-unknown-linux-gnu.tar.gz" \
        -o /tmp/uv.tar.gz \
    && echo "5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9  /tmp/uv.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/uv.tar.gz -C /tmp \
    && install -m 0755 /tmp/uv-x86_64-unknown-linux-gnu/uv /usr/local/bin/uv \
    && rm -rf /tmp/uv.tar.gz /tmp/uv-x86_64-unknown-linux-gnu

COPY .cursor/oracle-requirements.txt /tmp/oracle-requirements.txt
RUN python3 -m venv /opt/marrow/oracle-venv \
    && /opt/marrow/oracle-venv/bin/pip install --upgrade pip==26.3.1 \
    && /opt/marrow/oracle-venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.15.0+cpu torchvision==0.29.2+cpu \
    && /opt/marrow/oracle-venv/bin/pip install -r /tmp/oracle-requirements.txt \
    && rm -f /tmp/oracle-requirements.txt

COPY .cursor/weights.json .cursor/fetch-weights.py /opt/marrow/bootstrap/
RUN python3 /opt/marrow/bootstrap/fetch-weights.py \
    && chown -R ubuntu:ubuntu /opt/marrow

USER ubuntu
WORKDIR /home/ubuntu
