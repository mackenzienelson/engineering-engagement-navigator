# Self-contained image: dependencies, the MiniLM model, and a prebuilt vector index.
#   docker build -t navigator .
#   docker run --rm navigator "How can my company sponsor a capstone project?"     # retrieval only
#   docker run --rm -p 8008:8008 --env-file .env --entrypoint python navigator \
#       -m navigator.server --host 0.0.0.0                                         # full app
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY navigator/ navigator/
COPY data/ data/
COPY web/ web/

# Downloads MiniLM and builds vector_db/ at image build time, so containers start ready.
RUN python -m navigator.vector_search index

EXPOSE 8008
ENTRYPOINT ["python", "-m", "navigator.hybrid_search"]
