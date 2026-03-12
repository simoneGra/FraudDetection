"""Main orchestrator for the fraud detection pipeline.

Runs the 4-agent pipeline:
    DataLoaderAgent -> FeatureEngineerAgent -> FraudAnalyzerAgent -> OutputWriterAgent

Token optimization is handled inside FraudAnalyzerAgent -- most transactions
are classified by rule-based scoring alone with zero LLM tokens.

Usage:
    cd solution && python3 main.py

Environment:
    DATA_FOLDER=<folder_name>  (default: The Truman Show_train)
"""
import sys
import time
from pathlib import Path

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
    print(f"Data dir   : {config.DATA_DIR}")
    print(f"Model      : {config.MODEL_ID}")
    print(f"{'='*60}\n")

    tracer = PipelineTracer(session_id=session_id)
    langfuse_handler = tracer.get_callback_handler()

    # -- Agent 1: Load data ------------------------------------------------
    with tracer.agent_span("DataLoaderAgent"):
        bundle = DataLoaderAgent(data_dir=config.DATA_DIR).run()
    print(f"  Loaded {len(bundle.transactions)} transactions, {len(bundle.users)} users\n")

    # -- Agent 2: Compute features -----------------------------------------
    with tracer.agent_span("FeatureEngineerAgent"):
        features = FeatureEngineerAgent().run(bundle)
    print(f"  Feature engineering complete for {len(features)} transactions\n")

    # -- Agent 3: Classify (token-optimized) -------------------------------
    with tracer.agent_span("FraudAnalyzerAgent"):
        predictions = FraudAnalyzerAgent(langfuse_handler=langfuse_handler).run(features, bundle)

    llm_count = sum(1 for p in predictions.values() if p.source == "llm")
    rule_count = sum(1 for p in predictions.values() if p.source in ("rule_high", "rule_low"))
    fallback_count = len(predictions) - llm_count - rule_count
    print(f"  Rule-based: {rule_count} | LLM: {llm_count} | Fallback: {fallback_count}\n")

    # -- Agent 4: Write output ---------------------------------------------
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
