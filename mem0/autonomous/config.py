from pydantic import BaseModel, Field


class AutonomousMemoryConfig(BaseModel):
    """Configuration for the autonomous memory pipeline."""

    importance_threshold: float = Field(
        0.7,
        ge=0.0,
        le=1.0,
        description="Minimum memorability score required before extracting memories.",
    )
    duplicate_score_threshold: float = Field(
        0.9,
        ge=0.0,
        le=1.0,
        description="Similarity score above which a memory is treated as a duplicate.",
    )
    deduplication_limit: int = Field(
        3,
        ge=1,
        description="Number of nearest neighbors to inspect while deduplicating.",
    )
    buffer_size: int = Field(
        10,
        ge=1,
        description="Number of recent messages to keep for context while extracting memories.",
    )
    context_window: int = Field(
        5,
        ge=1,
        description="How many of the most recent messages should be passed to the extractor.",
    )
    importance_prompt: str = Field(
        default=(
            "Score 0.0-1.0 how memorable this message is for personalization.\n"
            "Return only a number. Higher scores indicate personal facts, preferences, goals, or constraints.\n"
            "Message: {message}"
        ),
        description="Prompt used to score memorability of a single message.",
    )
    extraction_prompt: str = Field(
        default=(
            "You are a memory extractor. From the recent conversation, pull concise items that improve future personalization.\n"
            "Return a JSON array where each entry looks like:\n"
            "{{\"category\": \"preference|fact|goal|relationship|context\", \"content\": \"concise statement\", "
            "\"confidence\": 0.0-1.0, \"evidence\": \"quote or span\", \"metadata\": {{}}}}\n"
            "Conversation:\n{context}\n"
            "Return only valid JSON."
        ),
        description="Prompt used to extract structured memories from conversation context.",
    )

    model_config = {
        "validate_assignment": True,
    }
