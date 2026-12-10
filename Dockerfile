# chotta_bheem over HTTP. Runs on any container host; render.yaml builds from this file.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install . && useradd --create-home --uid 10001 bheem

USER bheem
# Listen on every interface, on whatever port the platform hands over in PORT.
# Serving beyond localhost needs CHOTTA_TOKEN; without it the server will not start.
ENV CHOTTA_HOST=0.0.0.0 \
    PORT=8000
EXPOSE 8000
CMD ["chotta-bheem", "--http"]
