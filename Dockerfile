FROM python:3.12.11-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml uv.lock requirements.txt ./
RUN uv venv --seed
RUN . .venv/bin/activate
RUN uv python pin 3.12
RUN uv pip install -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uv", "run", "backend.py"]
