"""
Main Entry Point: Code-Mixed Machine Translation Pipeline
=========================================================
Model:   facebook/nllb-200-distilled-600M
Dataset: LinCE (Hindi-English / Spanish-English)
Tasks:   train | evaluate | translate | demo

Usage:
    python main.py --mode train --lang-pair hi-en
    python main.py --mode translate --model-path ./nllb_codemixed_output --text "Mujhe help chahiye"
    python main.py --mode demo --model-path ./nllb_codemixed_output
    python main.py --mode evaluate --model-path ./nllb_codemixed_output --lang-pair hi-en
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime
from typing import Optional

import torch

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING SETUP
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(log_dir: str = "./logs"):
    """Configure logging to both console and file."""
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file),
        ],
    )
    return logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS (after logging setup)
# ─────────────────────────────────────────────────────────────────────────────

from config import ModelConfig, TrainingConfig, DataConfig, LANGUAGE_PAIR_CONFIG
from data_pipeline import LinCEDatasetLoader, NLLBTokenizationPipeline
from trainer import NLLBModelLoader, CodeMixedMTTrainer
from inference import CodeMixedTranslator, run_translation_examples, build_hf_pipeline


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE MODES
# ─────────────────────────────────────────────────────────────────────────────

def run_training(args, logger):
    """Full training pipeline: load data → preprocess → tokenize → train → evaluate."""

    # ── Configuration ────────────────────────────────────────────────────────
    model_cfg = ModelConfig()
    train_cfg = TrainingConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
    )
    data_cfg = DataConfig(
        language_pair=args.lang_pair,
        max_samples=args.max_samples,
    )

    # Get language codes for selected pair
    lang_config = LANGUAGE_PAIR_CONFIG.get(args.lang_pair)
    if lang_config is None:
        raise ValueError(f"Unknown language pair: {args.lang_pair}. Options: {list(LANGUAGE_PAIR_CONFIG.keys())}")

    src_lang = lang_config["src_lang"]
    tgt_lang = lang_config["tgt_lang"]

    logger.info(f"Language pair: {args.lang_pair} ({lang_config['description']})")
    logger.info(f"src_lang: {src_lang} | tgt_lang: {tgt_lang}")

    # ── Step 1: Load Data ────────────────────────────────────────────────────
    loader = LinCEDatasetLoader(
        language_pair=data_cfg.language_pair,
        data_dir=data_cfg.data_dir,
        max_samples=data_cfg.max_samples,
    )

    if args.train_csv and args.val_csv and args.test_csv:
        dataset = loader.load_from_csv(args.train_csv, args.val_csv, args.test_csv)
    else:
        dataset = loader.load_from_huggingface()

    # ── Step 2: Preprocess ───────────────────────────────────────────────────
    dataset = loader.preprocess_dataset(dataset)

    logger.info("Dataset after preprocessing:")
    for split, ds in dataset.items():
        logger.info(f"  {split}: {len(ds)} examples")
        if len(ds) > 0:
            logger.info(f"    Sample — source: '{ds[0]['source'][:80]}...'")
            logger.info(f"    Sample — target: '{ds[0]['target'][:80]}...'")

    # ── Step 3: Tokenize ─────────────────────────────────────────────────────
    tokenizer_pipeline = NLLBTokenizationPipeline(
        model_name=model_cfg.model_name,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        max_input_length=model_cfg.max_input_length,
        max_target_length=model_cfg.max_target_length,
    )

    tokenized_datasets = tokenizer_pipeline.prepare_dataset(dataset)

    # ── Step 4: Load Model ───────────────────────────────────────────────────
    model_loader = NLLBModelLoader(model_name=model_cfg.model_name)
    model = model_loader.load()

    if args.gradient_checkpointing:
        model = model_loader.enable_gradient_checkpointing(model)

    # ── Step 5: Train ────────────────────────────────────────────────────────
    mt_trainer = CodeMixedMTTrainer(
        model=model,
        tokenizer=tokenizer_pipeline.tokenizer,
        tokenized_datasets=tokenized_datasets,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        training_config=train_cfg,
        model_config=model_cfg,
    )

    train_results = mt_trainer.train()
    trainer = train_results["trainer"]

    logger.info("Training complete!")
    logger.info(f"Best model saved to: {train_cfg.output_dir}")

    # ── Step 6: Test Evaluation ──────────────────────────────────────────────
    test_results = mt_trainer.evaluate_test(trainer)
    if isinstance(test_results, tuple):
        test_metrics, preds, refs = test_results
    else:
        test_metrics = test_results
        preds, refs = [], []

    logger.info("\n" + "=" * 50)
    logger.info("TEST SET RESULTS:")
    for k, v in test_metrics.items():
        logger.info(f"  {k.upper():15s}: {v:.4f}")
    logger.info("=" * 50)

    # Save results to JSON
    results_path = os.path.join(train_cfg.output_dir, "test_results.json")
    with open(results_path, "w") as f:
        json.dump({"test_metrics": test_metrics, "language_pair": args.lang_pair}, f, indent=2)
    logger.info(f"Results saved to: {results_path}")

    # ── Step 7: Quick Inference Demo ─────────────────────────────────────────
    logger.info("Running post-training translation examples...")
    translator = CodeMixedTranslator(
        model_path=train_cfg.output_dir,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
    )
    run_translation_examples(translator, args.lang_pair)


def run_evaluate(args, logger):
    """Evaluate a trained model on the test set."""
    from data_pipeline import LinCEDatasetLoader, NLLBTokenizationPipeline
    from trainer import TranslationMetrics
    import numpy as np

    lang_config = LANGUAGE_PAIR_CONFIG[args.lang_pair]
    src_lang = lang_config["src_lang"]
    tgt_lang = lang_config["tgt_lang"]

    # Load and preprocess data
    loader = LinCEDatasetLoader(language_pair=args.lang_pair)
    dataset = loader.load_from_huggingface()
    dataset = loader.preprocess_dataset(dataset)

    # Load translator
    translator = CodeMixedTranslator(
        model_path=args.model_path,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
    )

    # Get test set
    test_data = dataset.get("test", dataset.get("validation"))
    sources = test_data["source"]
    references = test_data["target"]

    logger.info(f"Evaluating on {len(sources)} test examples...")

    # Translate
    predictions = translator.translate_batch_chunked(sources, batch_size=args.batch_size)

    # Compute metrics
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    metrics = TranslationMetrics(tokenizer, tgt_lang)
    results = metrics.evaluate_test_set(predictions, references, sources)

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    for k, v in results.items():
        print(f"  {k.upper():15s}: {v:.4f}")
    print("=" * 50)

    # Save sample predictions
    sample_output = []
    for src, pred, ref in zip(sources[:10], predictions[:10], references[:10]):
        sample_output.append({"source": src, "prediction": pred, "reference": ref})

    print("\nSAMPLE PREDICTIONS:")
    for item in sample_output:
        print(f"  SRC: {item['source']}")
        print(f"  PRE: {item['prediction']}")
        print(f"  REF: {item['reference']}")
        print()


def run_translate(args, logger):
    """Translate a single text or file using a trained model."""
    lang_config = LANGUAGE_PAIR_CONFIG[args.lang_pair]
    src_lang = lang_config["src_lang"]
    tgt_lang = lang_config["tgt_lang"]

    translator = CodeMixedTranslator(
        model_path=args.model_path,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
    )

    if args.text:
        # Single text translation
        result = translator.translate(args.text, num_beams=4, return_scores=True)
        print(f"\nInput:       {args.text}")
        print(f"Translation: {result['translations']}")
        if result.get("scores"):
            print(f"Score:       {result['scores'][0]:.4f}")

    elif args.input_file:
        # File translation
        with open(args.input_file, "r", encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]

        logger.info(f"Translating {len(texts)} lines from {args.input_file}...")
        translations = translator.translate_batch_chunked(texts, batch_size=args.batch_size)

        output_path = args.output_file or args.input_file.replace(".txt", "_translated.txt")
        with open(output_path, "w", encoding="utf-8") as f:
            for t in translations:
                f.write(t + "\n")

        logger.info(f"Translations saved to: {output_path}")


def run_demo(args, logger):
    """Interactive terminal demo."""
    lang_config = LANGUAGE_PAIR_CONFIG[args.lang_pair]
    src_lang = lang_config["src_lang"]
    tgt_lang = lang_config["tgt_lang"]

    translator = CodeMixedTranslator(
        model_path=args.model_path,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
    )

    translator.interactive_demo()


# ─────────────────────────────────────────────────────────────────────────────
# ARGUMENT PARSING
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Code-Mixed Machine Translation with NLLB-200",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument(
        "--mode",
        choices=["train", "evaluate", "translate", "demo"],
        default="train",
        help="Pipeline mode: train | evaluate | translate | demo",
    )
    parser.add_argument(
        "--lang-pair",
        choices=["hi-en", "es-en", "en-hi"],
        default="hi-en",
        help="Language pair for translation",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="./nllb_codemixed_output",
        help="Path to fine-tuned model (for evaluate/translate/demo modes)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./nllb_codemixed_output",
        help="Directory to save trained model",
    )

    # Data args
    parser.add_argument("--train-csv", type=str, help="Path to training CSV file")
    parser.add_argument("--val-csv", type=str, help="Path to validation CSV file")
    parser.add_argument("--test-csv", type=str, help="Path to test CSV file")
    parser.add_argument("--max-samples", type=int, help="Max samples to use (for debugging)")

    # Training args
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size per device")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Enable gradient checkpointing")

    # Translation args
    parser.add_argument("--text", type=str, help="Text to translate (translate mode)")
    parser.add_argument("--input-file", type=str, help="Input file for batch translation")
    parser.add_argument("--output-file", type=str, help="Output file for batch translation")

    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    logger = setup_logging()

    # Log system info
    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    logger.info(f"Mode: {args.mode.upper()}")

    mode_handlers = {
        "train": run_training,
        "evaluate": run_evaluate,
        "translate": run_translate,
        "demo": run_demo,
    }

    handler = mode_handlers[args.mode]
    handler(args, logger)


if __name__ == "__main__":
    main()
