"""Agent 4 — OutputWriterAgent

Writes final fraud predictions to the output file.

Output format: one entity_id per line, only entities classified as fraud (label=1).
Sorted alphabetically for deterministic output.

TODO tomorrow:
- Confirm output format required by the challenge (may differ from this default)
- Adjust filename pattern if needed
"""
from __future__ import annotations
from pathlib import Path
from .fraud_analyzer import Prediction


class OutputWriterAgent:
    """Writes final predictions to disk."""

    def __init__(self, output_dir: Path, eval_folder: str) -> None:
        self.output_dir = output_dir
        self.eval_folder = eval_folder

    def run(self, predictions: dict[str, Prediction]) -> Path:
        """Write predictions to output file and print summary.

        Returns:
            Path to the written output file.
        """
        fraud_ids = sorted(
            eid for eid, pred in predictions.items() if pred.label == 1
        )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / f"predictions_{self.eval_folder}.txt"
        output_path.write_text("\n".join(fraud_ids) + ("\n" if fraud_ids else ""))

        self._print_summary(predictions, fraud_ids, output_path)
        return output_path

    def _print_summary(
        self,
        predictions: dict[str, Prediction],
        fraud_ids: list[str],
        output_path: Path,
    ) -> None:
        total = len(predictions)
        flagged = len(fraud_ids)
        print(f"\n{'='*50}")
        print(f"Predictions written to: {output_path}")
        print(f"Total entities evaluated: {total}")
        print(f"Flagged as fraud: {flagged} / {total}")
        if fraud_ids:
            print("Fraud entities:")
            for eid in fraud_ids:
                src = predictions[eid].source
                print(f"  {eid} (source: {src})")
        print(f"{'='*50}\n")
