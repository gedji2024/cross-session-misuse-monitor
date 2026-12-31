# Light CPU image: enough to run the tests, the smoke run and `csmm report` on the committed
# raw outputs. The full pipeline also runs here but downloads the pinned data and open-weight
# models at run time (nothing is baked into the image). Not built in the authoring sandbox
# (no Docker daemon there): treat it as untested.
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends git curl make libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -e ".[dev,models]"
COPY . .
CMD ["make", "test", "smoke", "recompute"]
