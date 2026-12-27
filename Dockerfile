FROM python:3.14-slim
WORKDIR /lab
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && apt-get clean && rm -rf /var/lib/apt/lists/*
COPY requirements-cpu.lock requirements-research.lock ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-cpu.lock -r requirements-research.lock
COPY configs/ configs/
COPY src/ src/
COPY app/ app/
ENV PYTHONPATH=/lab/src PYTHONDONTWRITEBYTECODE=1
RUN python -m searchrank smoke
EXPOSE 8000
CMD ["python", "-m", "searchrank", "serve", "--profile", "fixture", "--container"]
