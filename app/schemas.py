"""Output schema of the service.

All money values are integer cents. The API only ever returns ExtractResponse,
so every response, whatever the input, matches one fixed JSON schema.
"""
import datetime as dt
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# A confidence is a probability-like score between 0 and 1.
Confidence = Annotated[float, Field(ge=0.0, le=1.0)]

ItemKind = Literal["product", "discount", "deposit"]
# Fixed category set; definitions and examples in docs/ANNOTATION.md.
Category = Literal[
    "Obst & Gemüse",
    "Milchprodukte",
    "Fleisch & Fisch",
    "Brot & Backwaren",
    "Getränke",
    "Snacks & Süßes",
    "Haushalt",
    "Vorrat & Konserven",
    "Sonstiges",
]
Status = Literal["ok", "flagged", "failed"]


class Item(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=1)
    # product: a normal article; discount: "Rabatt" line (usually negative);
    # deposit: "Pfand" or a deposit return (can be negative).
    kind: ItemKind = "product"
    # Can be a weight, e.g. 0.512 (kg).
    quantity: float = Field(default=1.0, gt=0)
    unit_price_cents: int | None = None
    # Negative for discounts and deposit returns.
    amount_cents: int
    # Filled by the categorizer, only for kind == "product".
    category: Category | None = None
    # Per-field confidence, e.g. {"name": 0.93, "amount_cents": 0.88}.
    confidence: dict[str, Confidence] = Field(default_factory=dict)


class Receipt(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    store: str | None = None
    date: dt.date | None = None
    items: list[Item] = Field(min_length=1)
    total_cents: int | None = None
    # Per-field confidence for the receipt-level fields.
    confidence: dict[str, Confidence] = Field(default_factory=dict)


class ExtractResponse(BaseModel):
    status: Status
    data: Receipt | None = None
    errors: list[str] = Field(default_factory=list)
    input_type: Literal["image", "text"] = "image"
    # OCR output after redaction.
    source_text: str | None = None
    extractor: str = "unknown"
    timings_ms: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def status_matches_data(self) -> "ExtractResponse":
        # failed <=> no data; flagged must say why.
        if self.status == "failed" and self.data is not None:
            raise ValueError("status 'failed' must not carry data")
        if self.status != "failed" and self.data is None:
            raise ValueError(f"status '{self.status}' needs data")
        if self.status in ("failed", "flagged") and not self.errors:
            raise ValueError(f"status '{self.status}' needs at least one error")
        return self
