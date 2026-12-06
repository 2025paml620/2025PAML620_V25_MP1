"""Small token-budget helper for fitting a prompt to a fixed context window."""


class TokenBudget:
    """Count prompt text and calculate the input allowance after reservations."""

    def __init__(
        self,
        tokenizer,
        context_window: int,
        response_tokens: int,
        overhead_margin: int,
    ):
        if context_window <= 0:
            raise ValueError("context_window must be positive")
        if response_tokens < 0 or overhead_margin < 0:
            raise ValueError("token reservations cannot be negative")

        self.tokenizer = tokenizer
        self.context_window = int(context_window)
        self.response_tokens = int(response_tokens)
        self.overhead_margin = int(overhead_margin)
        self.input_budget_tokens = max(
            0,
            self.context_window - self.response_tokens - self.overhead_margin,
        )

    def count(self, text: str) -> int:
        """Count a complete prompt as text, treating user-supplied special-token
        spellings as ordinary text rather than letting them affect tokenization.
        """
        return len(self.tokenizer.encode(text, disallowed_special=()))

    def fits(self, text: str) -> bool:
        return self.count(text) <= self.input_budget_tokens
