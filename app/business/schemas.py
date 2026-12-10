from datetime import date
from typing import Literal
from pydantic import BaseModel, Field, model_validator


class Register(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^\S+$")
    email: str = Field(
        min_length=3, max_length=128, pattern=r"^[^\s@]+@[^\s@]+\.[^\s@]+$"
    )
    password: str = Field(min_length=6, max_length=128)


class Login(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class KBInput(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str | None = None
    embeddingModel: str = "service-config"
    llmModel: str = "service-config"
    rerankModel: str = "service-config"
    searchMode: Literal["HYBRID", "KEYWORD", "VECTOR"] = "HYBRID"
    chunkSize: int = Field(default=800, ge=200, le=2000)
    chunkOverlap: int = Field(default=120, ge=0, le=500)
    topK: int = Field(default=12, ge=1, le=50)
    rerankTopN: int = Field(default=5, ge=1, le=20)
    scoreThreshold: float = Field(default=0, ge=0, le=1)

    @model_validator(mode="after")
    def overlap(self):
        if self.chunkOverlap >= self.chunkSize:
            raise ValueError("overlap must be smaller than chunk size")
        return self


class KBUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=128)
    description: str | None = None
    embeddingModel: str | None = None
    llmModel: str | None = None
    rerankModel: str | None = None
    searchMode: Literal["HYBRID", "KEYWORD", "VECTOR"] | None = None
    chunkSize: int | None = Field(default=None, ge=200, le=2000)
    chunkOverlap: int | None = Field(default=None, ge=0, le=500)
    topK: int | None = Field(default=None, ge=1, le=50)
    rerankTopN: int | None = Field(default=None, ge=1, le=20)
    scoreThreshold: float | None = Field(default=None, ge=0, le=1)


class Question(BaseModel):
    refreshSources: bool = False
    purchasedOn: date | None = None
    deliveredOn: date | None = None
    applicationOn: date | None = None
    channel: Literal['direct','marketplace'] | None = None
    category: Literal['standard_accessory','customized'] | None = None
    action: Literal['return','exchange'] | None = None
    policyKey: str | None = Field(default=None,min_length=1,max_length=128)
    policyDate: date | None = None
    identity: str | None = Field(default=None,min_length=1,max_length=128)
    kbId: int = Field(gt=0)
    sessionId: int | None = None
    question: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    searchMode: Literal["hybrid", "keyword", "vector"] | None = None


class URLInput(BaseModel):
    url: str = Field(min_length=1, max_length=2000)
