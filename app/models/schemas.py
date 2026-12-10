from pydantic import BaseModel, Field


class Reference(BaseModel):
    sourceUrl: str | None = None
    sourceCheckedAt: float | None = None
    sourceContentHash: str | None = None
    sourceFresh: bool | None = None
    chunkId: str = ''
    docId: str
    filename: str
    pageNo: int | None = None
    pageEnd: int | None = None
    section: str | None = None
    evidenceStructure: dict | None = None
    content: str
    score: float
    vectorScore: float | None = None
    bm25Score: float | None = None
    fusionScore: float | None = None
    rerankScore: float | None = None
    selected: bool = True


class ChunkResponse(BaseModel):
    chunkId: str
    docId: str
    filename: str
    chunkIndex: int
    pageNo: int | None = None
    section: str | None = None
    content: str


class ChunkListResponse(BaseModel):
    chunks: list[ChunkResponse]


class ChatRequest(BaseModel):
    kbId: int
    sessionId: int | None = None
    question: str = Field(min_length=1, max_length=2000)
    searchMode: str = "hybrid"
    topK: int = Field(default=12, ge=1, le=50)
    rerankTopN: int = Field(default=5, ge=1, le=20)
    scoreThreshold: float = 0.0


class ChatResponse(BaseModel):
    queryId: str | None = None
    answer: str
    references: list[Reference]


class IndexResponse(BaseModel):
    chunkCount: int


class UrlIndexRequest(BaseModel):
    kbId: int
    docId: int
    url: str
    chunkSize: int = Field(default=800, ge=200, le=2000)
    chunkOverlap: int = Field(default=120, ge=0, le=500)


class TextIndexRequest(BaseModel):
    kbId: int
    docId: int
    filename: str
    content: str
    chunkSize: int = Field(default=800, ge=200, le=2000)
    chunkOverlap: int = Field(default=120, ge=0, le=500)


class AgentRequest(BaseModel):
    kbId: int
    input: str
    tools: list[str] = []


class TraceItem(BaseModel):
    step: int
    tool: str
    status: str
    message: str
    input: str | None = None
    output: str | None = None
    latencyMs: int = 0
    errorMessage: str | None = None


class AgentResponse(BaseModel):
    answer: str
    trace: list[TraceItem]


class QueryLogResponse(BaseModel):
    policyDecision: dict | None = None
    queryId: str
    query: str
    searchMode: str
    topK: int
    rerankTopN: int
    latencyMs: int
    referenceCount: int
    rejected: bool = False
    references: list[Reference]
    createdAt: str


class QueryLogListResponse(BaseModel):
    logs: list[QueryLogResponse]


class EvaluationResponse(BaseModel):
    total: int
    answered: int
    hitRate: float
    recallAt1: float = 0.0
    recallAt3: float = 0.0
    recallAt5: float = 0.0
    mrr: float = 0.0
    avgLatencyMs: float
    avgReferences: float
    cases: list[dict]
    strategies: list[dict] = []


class ModelStatusResponse(BaseModel):
    mode: str = 'live'
    apiKeyConfigured: bool = False
    rerankEnabled: bool = False
    embeddingProvider: str
    embeddingModel: str
    vectorStore: str
    rerankModel: str
    llmProvider: str
    llmModel: str
    externalLlmEnabled: bool


class ExplainHit(BaseModel):
    rank: int
    chunkId: str
    documentName: str
    vectorScore: float
    bm25Score: float
    fusionScore: float
    rerankScore: float
    selected: bool
    content: str


class LatencyBreakdown(BaseModel):
    rewriteLatencyMs: int = 0
    vectorSearchLatencyMs: int = 0
    bm25SearchLatencyMs: int = 0
    fusionLatencyMs: int = 0
    rerankLatencyMs: int = 0
    llmLatencyMs: int = 0
    totalLatencyMs: int = 0


class QueryExplainResponse(BaseModel):
    policyDecision: dict | None = None
    answerProtocol: str = 'legacy'
    evidenceContract: dict | None = None
    contractValidationError: str | None = None
    conditionCompleteness: str | None = None
    rawAnswer: str | None = None
    modelCalled: bool = False
    answerStatus: str = 'no_evidence'
    queryId: str | None = None
    userQuery: str
    rewrittenQuery: str
    vectorResults: list[ExplainHit]
    bm25Results: list[ExplainHit]
    fusionResults: list[ExplainHit]
    rerankResults: list[ExplainHit]
    finalContext: list[ExplainHit]
    latency: LatencyBreakdown
    answer: str
    references: list[Reference]
    confidenceStatus: str


class EvaluationRequest(BaseModel):
    resume: bool = False
    datasetRole: str = Field(default="unspecified", pattern="^(development|held-out-acceptance|unspecified)$")
    cases: list[dict] | None = None
    generate: bool = False
    topK: int = Field(default=8, ge=5, le=30)


class PromptPreviewResponse(BaseModel):
    queryId: str
    systemPrompt: str
    userQuestion: str
    retrievedContext: str
    references: list[Reference]
    finalPrompt: str
    estimatedTokens: int


class FeedbackRequest(BaseModel):
    rating: str
    comment: str | None = None


class FeedbackResponse(BaseModel):
    queryId: str
    rating: str
    saved: bool
