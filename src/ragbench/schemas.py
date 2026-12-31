"""Contracts for questions and chunk-independent evidence."""

from datetime import date as Date
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Text = Annotated[str, Field(min_length=1)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True, allow_inf_nan=False
    )


class Corpus(Record):
    version: Text
    blocks_sha256: Digest


class Passage(Record):
    id: Text
    document_id: Text
    block_id: Text
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    span_sha256: Digest

    @model_validator(mode="after")
    def ordered_offsets(self) -> Self:
        if self.start >= self.end:
            raise ValueError("Evidence must cover a nonempty [start, end) interval")
        return self


class EvidenceGroup(Record):
    fact: Text
    any_of: list[Text] = Field(min_length=1)


class NumericAnswer(Record):
    value: float
    unit: Text
    period: Text
    tolerance: float = Field(default=0, ge=0)


class TextAnswer(Record):
    text: Text
    aliases: list[Text] = Field(default_factory=list)


class Review(Record):
    status: Literal["draft", "verified"]
    reviewer: Text | None
    date: Date | None
    notes: str

    @model_validator(mode="after")
    def check_review(self) -> Self:
        if self.status == "verified" and not (self.reviewer and self.date and self.notes):
            raise ValueError("Verified records need a reviewer, date and review notes")
        return self


class Question(Record):
    id: Text
    corpus_version: Text
    family_id: Text
    split: Literal["dev", "regression", "holdout"]
    category: Literal[
        "numerical", "factual", "semantic", "technical", "cross_document", "unanswerable"
    ]
    tags: list[Text]
    question: Text
    answerable: bool
    expected_answer: NumericAnswer | TextAnswer | None
    evidence_groups: list[EvidenceGroup]
    review: Review

    @model_validator(mode="after")
    def check_labels(self) -> Self:
        if self.answerable != (self.category != "unanswerable"):
            raise ValueError("Category and answerability disagree")
        if not self.answerable:
            if self.expected_answer is not None or self.evidence_groups or not self.review.notes:
                raise ValueError("Negatives require null answer, no evidence and a search note")
            return self
        if self.expected_answer is None or not self.evidence_groups:
            raise ValueError("Answerable questions require an answer and evidence")
        if self.category == "numerical" and not isinstance(self.expected_answer, NumericAnswer):
            raise ValueError("Numerical questions require a value, unit and period")
        facts = [group.fact for group in self.evidence_groups]
        if len(facts) != len(set(facts)):
            raise ValueError("Use one evidence group per distinct fact")
        for group in self.evidence_groups:
            if len(group.any_of) != len(set(group.any_of)):
                raise ValueError("Duplicate alternative in an evidence group")
        return self
