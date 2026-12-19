# Receipt Struct Parser: API (Swagger UI at /docs)
#   docker build -t receipt-parser .
#   docker run -p 8000:8000 -v $(pwd)/storage:/data receipt-parser
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-deu tesseract-ocr-eng libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src ./src
COPY models ./models

ENV RECEIPTS_DB=/data/receipts.db \
    PYTHONPATH=/app/src \
    RECEIPT_PARSER_ROOT=/app \
    OMP_THREAD_LIMIT=1
RUN mkdir -p /data
EXPOSE 8000
# PORT is set by most hosts (Render, Railway, Fly); 8000 locally
CMD ["sh", "-c", "uvicorn receipt_parser.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
