"""Main orchestrator for the fraud detection pipeline.

Runs the 4-agent pipeline:
    DataLoaderAgent → FeatureEngineerAgent → FraudAnalyzerAgent → OutputWriterAgent

Token optimization is handled inside FraudAnalyzerAgent — most entities are
classified by rule-based scoring alone with zero LLM tokens.

Usage:
    cd solution && python3 main.py

Environment:
    DATA_FOLDER=<folder_name>  (default: public_lev_1, searched in data/training then data/evaluation)
"""
import sys
import time
from pathlib import Path

# Add solution/ to path so agents can import config
sys.path.insert(0, str(Path(__file__).parent))

import config
from agents.data_loader import DataLoaderAgent
from agents.feature_engineer import FeatureEngineerAgent
from agents.fraud_analyzer import FraudAnalyzerAgent
from agents.output_writer import OutputWriterAgent
from utils.langfuse_tracker import PipelineTracer, generate_session_id


def main() -> None:
    start = time.time()
    session_id = generate_session_id()
    eval_folder = config.DATA_FOLDER

    print(f"\n{'='*60}")
    print(f"Fraud Detection Pipeline")
    print(f"Session ID : {session_id}")
    print(f"Dataset    : {eval_folder}")
    print(f"Model      : {config.MODEL_ID}")
    print(f"{'='*60}\n")

    tracer = PipelineTracer(session_id=session_id)
    langfuse_handler = tracer.get_callback_handler()

    # ── Agent 1: Load data ────────────────────────────────────────────────────
    with tracer.agent_span("DataLoaderAgent"):
        bundle = DataLoaderAgent(
            train_dir=config.TRAIN_DIR,
            eval_dir=config.EVAL_DIR,
        ).run()
    print(f"  Loaded {len(bundle.entity_ids)} entities\n")

    # ── Agent 2: Compute features ─────────────────────────────────────────────
    with tracer.agent_span("FeatureEngineerAgent"):
        features = FeatureEngineerAgent().run(bundle)
    print(f"  Feature engineering complete for {len(features)} entities\n")

    # ── Agent 3: Classify (token-optimized) ───────────────────────────────────
    with tracer.agent_span("FraudAnalyzerAgent"):
        predictions = FraudAnalyzerAgent(langfuse_handler=langfuse_handler).run(features)

    llm_count = sum(1 for p in predictions.values() if p.source == "llm")
    rule_count = len(predictions) - llm_count
    print(f"  Rule-based: {rule_count} entities | LLM: {llm_count} entities\n")

    # ── Agent 4: Write output ─────────────────────────────────────────────────
    with tracer.agent_span("OutputWriterAgent"):
        output_path = OutputWriterAgent(
            output_dir=config.OUTPUT_DIR,
            eval_folder=eval_folder,
        ).run(predictions)

    tracer.flush()
    elapsed = time.time() - start
    print(f"Pipeline completed in {elapsed:.2f}s")
    print(f"Output: {output_path}\n")


if __name__ == "__main__":
    main()
