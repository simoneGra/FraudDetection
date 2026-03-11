"""Agent 1 — DataLoaderAgent

Loads all data sources for the fraud detection pipeline.

TODO tomorrow:
- Inspect dataset files and add fields to TransactionRecord
- Add additional data sources to DataBundle if needed (users, metadata, etc.)
- Implement _load_transactions(), _load_* methods
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TransactionRecord:
    """Represents a single raw record from the dataset.

    TODO: replace/extend these placeholder fields with actual dataset columns.
    """
    transaction_id: str
    entity_id: str          # account ID, card ID, user ID — rename to match dataset
    raw: dict = field(default_factory=dict)  # keep full row for flexibility


@dataclass
class DataBundle:
    """Container passed from DataLoaderAgent to the rest of the pipeline."""
    transactions: list[TransactionRecord]
    entity_ids: list[str]           # ordered, deduplicated list of entities to classify
    # TODO: add other data sources discovered in the dataset


class DataLoaderAgent:
    """Loads and normalizes all dataset files into a DataBundle."""

    def __init__(self, train_dir: Path, eval_dir: Path) -> None:
        self.train_dir = train_dir
        self.eval_dir = eval_dir

    def run(self) -> DataBundle:
        """Load all data and return a DataBundle.

        TODO: implement by reading actual dataset files.
        """
        # TODO: implement
        # transactions = self._load_transactions()
        # entity_ids = sorted({t.entity_id for t in transactions})
        # return DataBundle(transactions=transactions, entity_ids=entity_ids)
        raise NotImplementedError("DataLoaderAgent.run() — implement after inspecting dataset")

    def _load_transactions(self) -> list[TransactionRecord]:
        """Parse the main dataset file into TransactionRecord list.

        TODO: implement based on file format (CSV, JSON, etc.)
        """
        raise NotImplementedError
