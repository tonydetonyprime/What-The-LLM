"""What The LLM (local-ai-fit): Physics-based local LLM sizing and optimization engine."""

__version__ = "1.2.0"

from .service import (
    analyze_catalog,
    analyze_gguf,
    analyze_model,
    detect_hardware,
    get_engine_commands,
)

__all__ = [
    "__version__",
    "detect_hardware",
    "analyze_catalog",
    "analyze_model",
    "analyze_gguf",
    "get_engine_commands",
]
