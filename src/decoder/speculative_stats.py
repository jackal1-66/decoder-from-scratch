"""Statistics of speculative decoding, shared by the PyTorch and MLX implementations.

No framework imports, like ``decoder.config``.
"""

from dataclasses import dataclass


@dataclass
class SpeculativeStats:
    rounds: int = 0  # target forward passes after the prompt
    drafted: int = 0  # draft tokens proposed, per row
    accepted: int = 0  # draft tokens kept: by every row, the shortest accepted prefix
    passed: float = 0.0  # draft tokens that passed the test, averaged over the rows

    @property
    def acceptance_rate(self) -> float:
        """Fraction of draft tokens the batch kept."""
        return self.accepted / self.drafted if self.drafted else 0.0

    @property
    def row_acceptance_rate(self) -> float:
        """Fraction of draft tokens each row accepted on its own (before keeping the
        batch's shortest prefix); equal to ``acceptance_rate`` for one row."""
        return self.passed / self.drafted if self.drafted else 0.0

    @property
    def tokens_per_round(self) -> float:
        """Generated tokens per target forward pass; plain decoding gives 1."""
        return (self.accepted + self.rounds) / self.rounds if self.rounds else 0.0
