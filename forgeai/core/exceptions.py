"""Typed domain exceptions for ForgeAI."""


class ForgeAIError(Exception):
    """Base exception for all ForgeAI errors."""


class ConfigurationError(ForgeAIError):
    """Raised when configuration or environment settings are invalid."""


class ModelUnavailableError(ForgeAIError):
    """Raised when the configured LLM runtime or model is unreachable or missing."""


class StructuredOutputError(ForgeAIError):
    """Raised when an LLM fails to produce valid structured JSON after retries."""


class DocumentIngestionError(ForgeAIError):
    """Raised when source documents cannot be discovered or parsed."""


class UngroundableBriefError(ForgeAIError):
    """Raised when the Groundability Guard determines essential brief requirements have no document support."""


class AgentValidationError(ForgeAIError):
    """Raised when a declarative AgentDefinition fails validation or tool permission checks."""


class ToolExecutionError(ForgeAIError):
    """Raised when a registered tool fails validation or safe execution."""


class BudgetExceededError(ForgeAIError):
    """Raised when configured token or call budgets are exceeded."""
