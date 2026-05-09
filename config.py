"""
Configuration for Code-Mixed Machine Translation
Model: facebook/nllb-200-distilled-600M
Dataset: LinCE (Hindi-English, Spanish-English)
"""

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class ModelConfig:
    model_name: str = "facebook/nllb-200-distilled-600M"
    max_input_length: int = 128
    max_target_length: int = 128


@dataclass
class TrainingConfig:
    output_dir: str = "./nllb_codemixed_output"
    num_train_epochs: int = 5
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 16
    learning_rate: float = 3e-5
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    gradient_accumulation_steps: int = 2
    fp16: bool = True
    evaluation_strategy: str = "steps"
    eval_steps: int = 500
    save_strategy: str = "steps"
    save_steps: int = 500
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "bleu"
    greater_is_better: bool = True
    predict_with_generate: bool = True
    generation_max_length: int = 128
    logging_steps: int = 100
    report_to: List[str] = field(default_factory=lambda: ["none"])
    dataloader_num_workers: int = 4
    group_by_length: bool = True
    seed: int = 42


@dataclass
class DataConfig:
    dataset_name: str = "lince"
    language_pair: str = "hi-en"   # Options: "hi-en", "es-en"
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    data_dir: Optional[str] = "./data"
    max_samples: Optional[int] = None  # Set to int to limit for debugging


# NLLB-200 Official Language Codes
NLLB_LANGUAGE_CODES = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "hi_rom": "hin_Deva",   # Romanized Hindi still maps to Hindi
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "zh": "zho_Hans",
    "ar": "arb_Arab",
    "ru": "rus_Cyrl",
    "pt": "por_Latn",
}

# Language pair configurations
LANGUAGE_PAIR_CONFIG = {
    "hi-en": {
        "src_lang": "hin_Deva",
        "tgt_lang": "eng_Latn",
        "description": "Hinglish (Hindi-English code-mixed) to English",
    },
    "es-en": {
        "src_lang": "spa_Latn",
        "tgt_lang": "eng_Latn",
        "description": "Spanglish (Spanish-English code-mixed) to English",
    },
    "en-hi": {
        "src_lang": "eng_Latn",
        "tgt_lang": "hin_Deva",
        "description": "English to Hindi",
    },
}
