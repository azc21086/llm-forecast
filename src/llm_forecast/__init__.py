"""llm-forecast: forecast LLM tokens and spend through model turnover, compare against
standard methods on your own history, show model stages and account segments, and check
whether your pricing keeps its margin.

Method: Replacement and Expansion (Chopra, IEEE Access, under review) and the alignment test
from the usage-based forecasting and decision method (Chopra).
"""

__version__ = "0.1.0"

from .readers import load_tokens  # noqa: E402,F401
from .forecast import forecast_tokens  # noqa: E402,F401
from .segments import account_segments  # noqa: E402,F401
from .price import Plan, run_price_check  # noqa: E402,F401
