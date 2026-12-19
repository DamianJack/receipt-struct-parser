"""receipt_parser: German supermarket receipt photo -> validated JSON -> monthly spending.

Package layout
    core/            schema (Pydantic), validation rules, redaction
    ocr/             Tesseract OCR with image preprocessing
    categorization/  product name -> one of 9 categories
    baselines/       naive (floor) and rule-based extractors
    models/          learned extractors: BiLSTM-CRF, LLM with constrained decoding
    pipeline/        OCR -> extractor -> validation; extractor registry
    training/        synthetic data generator and BiLSTM-CRF training
    evaluation/      metrics and the evaluation runner
    api/             FastAPI service, SQLite storage, Swagger UI
"""
__version__ = "0.2.0"
