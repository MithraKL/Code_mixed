"""
Data Loading and Preprocessing for LinCE Code-Mixed Dataset

LinCE Dataset: Linguistic Code-switching Evaluation Benchmark
Source: https://ritual.uh.edu/lince/
Covers: Hindi-English (Hinglish) and Spanish-English (Spanglish)
"""

import re
import os
import json
import logging
import unicodedata
from typing import Dict, List, Optional, Tuple, Any

import pandas as pd
import numpy as np
from datasets import Dataset, DatasetDict, load_dataset, concatenate_datasets
from transformers import NllbTokenizer, AutoTokenizer

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. TEXT CLEANING & NORMALIZATION
# ─────────────────────────────────────────────────────────────────────────────

class CodeMixedTextCleaner:
    """
    Handles normalization and cleaning of code-mixed text (Hinglish / Spanglish).
    Preserves multilingual characters while removing noise.
    """

    def __init__(self, language_pair: str = "hi-en"):
        self.language_pair = language_pair
        # Repeated character pattern: 3+ same chars → 2
        self._repeat_pattern = re.compile(r'(.)\1{2,}')
        # URLs
        self._url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        )
        # User mentions / hashtags
        self._mention_pattern = re.compile(r'[@#]\w+')
        # Multiple whitespace
        self._whitespace_pattern = re.compile(r'\s+')
        # Emoji pattern (basic)
        self._emoji_pattern = re.compile(
            "["
            u"\U0001F600-\U0001F64F"  # emoticons
            u"\U0001F300-\U0001F5FF"  # symbols & pictographs
            u"\U0001F680-\U0001F6FF"  # transport & map
            u"\U0001F1E0-\U0001F1FF"  # flags
            u"\U00002702-\U000027B0"
            u"\U000024C2-\U0001F251"
            "]+", flags=re.UNICODE
        )

    def normalize_unicode(self, text: str) -> str:
        """Normalize unicode characters (NFC normalization)."""
        return unicodedata.normalize('NFC', text)

    def remove_urls(self, text: str) -> str:
        return self._url_pattern.sub(' ', text)

    def remove_mentions_hashtags(self, text: str) -> str:
        return self._mention_pattern.sub(' ', text)

    def remove_emojis(self, text: str) -> str:
        return self._emoji_pattern.sub(' ', text)

    def normalize_repeated_chars(self, text: str) -> str:
        """Reduce character repetition: 'sooooo' → 'soo' (keeps 2 for emphasis)."""
        return self._repeat_pattern.sub(r'\1\1', text)

    def normalize_punctuation(self, text: str) -> str:
        """Normalize various quotation marks and dashes to ASCII equivalents."""
        replacements = {
            '\u2018': "'", '\u2019': "'",  # curly single quotes
            '\u201c': '"', '\u201d': '"',  # curly double quotes
            '\u2013': '-', '\u2014': '-',  # en/em dashes
            '\u2026': '...',               # ellipsis
            '\u00a0': ' ',                 # non-breaking space
        }
        for orig, repl in replacements.items():
            text = text.replace(orig, repl)
        return text

    def normalize_hinglish(self, text: str) -> str:
        """
        Normalize common Romanized Hindi spelling variations.
        E.g., 'kya'/'kya' normalization, common transliteration variants.
        """
        if 'hi' not in self.language_pair:
            return text

        # Common Romanized Hindi normalization patterns
        hinglish_norms = {
            r'\bkya\b': 'kya',
            r'\bhai\b': 'hai',
            r'\bnahi[n]?\b': 'nahi',
            r'\bacha\b': 'accha',
            r'\bbhai\b': 'bhai',
            r'\byaar\b': 'yaar',
            r'\bthik\b': 'theek',
        }
        for pattern, replacement in hinglish_norms.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return text

    def clean(self, text: str) -> str:
        """Full cleaning pipeline."""
        if not isinstance(text, str) or not text.strip():
            return ""

        text = self.normalize_unicode(text)
        text = self.normalize_punctuation(text)
        text = self.remove_urls(text)
        text = self.remove_mentions_hashtags(text)
        text = self.remove_emojis(text)
        text = self.normalize_repeated_chars(text)

        if 'hi' in self.language_pair:
            text = self.normalize_hinglish(text)

        # Normalize whitespace (final step)
        text = self._whitespace_pattern.sub(' ', text).strip()
        return text


# ─────────────────────────────────────────────────────────────────────────────
# 2. LINCE DATASET LOADER
# ─────────────────────────────────────────────────────────────────────────────

class LinCEDatasetLoader:
    """
    Loads and prepares the LinCE benchmark dataset for machine translation.

    LinCE tasks supported:
    - lid_hineng: Language ID for Hindi-English
    - lid_spaeng: Language ID for Spanish-English
    - sa_hineng: Sentiment Analysis Hindi-English
    - sa_spaeng: Sentiment Analysis Spanish-English
    - mt_hineng: Machine Translation Hindi-English (primary task)

    For MT, we load the NMT parallel data.
    """

    def __init__(
        self,
        language_pair: str = "hi-en",
        data_dir: str = "./data",
        max_samples: Optional[int] = None,
    ):
        self.language_pair = language_pair
        self.data_dir = data_dir
        self.max_samples = max_samples
        self.cleaner = CodeMixedTextCleaner(language_pair)

        # Map language pair to LinCE task name
        self.task_map = {
            "hi-en": "mt_hineng",
            "es-en": "mt_spaeng",  # if available
        }

    def load_from_huggingface(self) -> DatasetDict:
        """
        Attempt to load LinCE from HuggingFace datasets hub.
        Falls back to synthetic generation if unavailable.
        """
        logger.info(f"Loading LinCE dataset for language pair: {self.language_pair}")

        try:
            # Try loading from HuggingFace
            dataset = load_dataset("lince", self.task_map.get(self.language_pair, "mt_hineng"))
            logger.info("Successfully loaded LinCE from HuggingFace hub.")
            return dataset
        except Exception as e:
            logger.warning(f"Could not load from HuggingFace: {e}")
            logger.info("Generating synthetic code-mixed dataset for demonstration...")
            return self._generate_synthetic_dataset()

    def _generate_synthetic_dataset(self) -> DatasetDict:
        """
        Generate a synthetic code-mixed parallel corpus for demonstration.
        In production, replace with actual LinCE data from:
        https://ritual.uh.edu/lince/ or Kaggle.
        """
        if self.language_pair == "hi-en":
            samples = [
                {"source": "Mujhe bahut zyada hunger lag raha hai, kuch khana chahiye", "target": "I am feeling very hungry, I need to eat something"},
                {"source": "Aaj ka weather bahut acha hai, let's go for a walk", "target": "Today's weather is very nice, let's go for a walk"},
                {"source": "Main office se late aaya, traffic bahut zyada tha", "target": "I came late from office, there was a lot of traffic"},
                {"source": "Yeh movie bahut boring thi, waste of time", "target": "This movie was very boring, waste of time"},
                {"source": "Kya aap mujhe help kar sakte ho is problem mein", "target": "Can you help me with this problem"},
                {"source": "Mere bhai ne kal ek new phone buy kiya", "target": "My brother bought a new phone yesterday"},
                {"source": "Hum log weekend pe picnic pe jaenge", "target": "We will go on a picnic this weekend"},
                {"source": "Yeh restaurant ka food bahut tasty hai", "target": "The food at this restaurant is very tasty"},
                {"source": "Main kal exam ke liye bahut padha", "target": "I studied a lot for the exam yesterday"},
                {"source": "Aapka favorite subject kya hai school mein", "target": "What is your favorite subject in school"},
                {"source": "Meri friend ne mujhe surprise party di", "target": "My friend gave me a surprise party"},
                {"source": "Ghar ka kaam khatam karo phir play karo", "target": "Finish the household work then play"},
                {"source": "Aaj bohot thak gaya hoon, need some rest", "target": "I am very tired today, need some rest"},
                {"source": "Yeh project deadline next week hai, tension ho rahi hai", "target": "This project deadline is next week, I am stressed"},
                {"source": "Coffee peete hain aur kuch discuss karte hain", "target": "Let's have coffee and discuss something"},
                {"source": "Mujhe shopping karna hai, market chaloge", "target": "I want to go shopping, will you come to the market"},
                {"source": "Bachpan mein main bahut naughty tha", "target": "I was very naughty in childhood"},
                {"source": "Kal raat ki party mein bahut maza aaya", "target": "Yesterday night's party was a lot of fun"},
                {"source": "Tumhara kya plan hai agle mahine ke liye", "target": "What is your plan for next month"},
                {"source": "Yeh book padho, bahut interesting hai", "target": "Read this book, it is very interesting"},
            ] * 50  # Repeat to create larger dataset
        else:  # es-en Spanglish
            samples = [
                {"source": "Voy a la store para comprar some groceries", "target": "I'm going to the store to buy some groceries"},
                {"source": "El weather está muy nice hoy", "target": "The weather is very nice today"},
                {"source": "Tengo que hacer el homework antes de salir", "target": "I have to do the homework before going out"},
                {"source": "Mi familia va a tener una barbecue este weekend", "target": "My family is going to have a barbecue this weekend"},
                {"source": "Necesito upgradar mi phone, el mío está muy old", "target": "I need to upgrade my phone, mine is very old"},
                {"source": "Vamos al mall después de la clase", "target": "We're going to the mall after class"},
                {"source": "El party estuvo muy fun anoche", "target": "The party was very fun last night"},
                {"source": "Tengo un meeting importante mañana en la office", "target": "I have an important meeting tomorrow at the office"},
                {"source": "Me gustó mucho el movie que vimos", "target": "I really liked the movie we watched"},
                {"source": "Voy a tomar un break, estoy muy cansado", "target": "I'm going to take a break, I'm very tired"},
            ] * 100

        # Shuffle and split
        np.random.seed(42)
        indices = np.random.permutation(len(samples))
        samples = [samples[i] for i in indices]

        if self.max_samples:
            samples = samples[:self.max_samples]

        n = len(samples)
        train_end = int(n * 0.8)
        val_end = int(n * 0.9)

        def make_dataset(data):
            return Dataset.from_dict({
                "source": [d["source"] for d in data],
                "target": [d["target"] for d in data],
            })

        return DatasetDict({
            "train": make_dataset(samples[:train_end]),
            "validation": make_dataset(samples[train_end:val_end]),
            "test": make_dataset(samples[val_end:]),
        })

    def load_from_csv(self, train_path: str, val_path: str, test_path: str) -> DatasetDict:
        """
        Load dataset from local CSV files.
        Expected columns: 'source', 'target'
        """
        logger.info("Loading dataset from local CSV files...")

        def load_csv(path):
            df = pd.read_csv(path)
            assert 'source' in df.columns and 'target' in df.columns, \
                f"CSV must have 'source' and 'target' columns. Found: {df.columns.tolist()}"
            return Dataset.from_pandas(df[['source', 'target']].dropna())

        return DatasetDict({
            "train": load_csv(train_path),
            "validation": load_csv(val_path),
            "test": load_csv(test_path),
        })

    def preprocess_dataset(self, dataset: DatasetDict) -> DatasetDict:
        """Apply cleaning and filtering to all splits."""
        logger.info("Preprocessing dataset...")

        def clean_example(example):
            src = self.cleaner.clean(example['source'])
            tgt = self.cleaner.clean(example['target'])
            return {"source": src, "target": tgt, "valid": bool(src and tgt)}

        cleaned = dataset.map(
            clean_example,
            desc="Cleaning text",
            num_proc=4,
        )

        # Filter out empty examples
        cleaned = cleaned.filter(lambda x: x['valid'], desc="Filtering invalid examples")

        # Remove the 'valid' helper column
        cleaned = cleaned.remove_columns(['valid'])

        # Log stats
        for split, ds in cleaned.items():
            logger.info(f"  {split}: {len(ds)} examples")

        return cleaned


# ─────────────────────────────────────────────────────────────────────────────
# 3. TOKENIZATION
# ─────────────────────────────────────────────────────────────────────────────

class NLLBTokenizationPipeline:
    """
    Handles tokenization of code-mixed text pairs for NLLB-200.
    NLLB requires explicit src_lang and tgt_lang in the tokenizer.
    """

    def __init__(
        self,
        model_name: str,
        src_lang: str,
        tgt_lang: str,
        max_input_length: int = 128,
        max_target_length: int = 128,
    ):
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length

        logger.info(f"Loading tokenizer: {model_name}")
        logger.info(f"  src_lang: {src_lang} | tgt_lang: {tgt_lang}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
        )

    def tokenize_function(self, examples: Dict[str, List]) -> Dict[str, Any]:
        """
        Tokenize source and target texts for seq2seq training.
        Sets up input_ids, attention_mask, and labels correctly.
        """
        # Set source language for encoding
        self.tokenizer.src_lang = self.src_lang

        # Tokenize source (code-mixed input)
        model_inputs = self.tokenizer(
            examples['source'],
            max_length=self.max_input_length,
            padding='max_length',
            truncation=True,
            return_tensors=None,  # return lists for dataset.map
        )

        # Tokenize target (clean language output)
        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                examples['target'],
                max_length=self.max_target_length,
                padding='max_length',
                truncation=True,
                return_tensors=None,
            )

        # Replace padding token ids in labels with -100 so they're ignored in loss
        labels_ids = labels['input_ids']
        labels_ids = [
            [(token_id if token_id != self.tokenizer.pad_token_id else -100)
             for token_id in label]
            for label in labels_ids
        ]

        model_inputs['labels'] = labels_ids
        return model_inputs

    def prepare_dataset(self, dataset: DatasetDict, batch_size: int = 1000) -> DatasetDict:
        """Apply tokenization to all splits."""
        logger.info("Tokenizing dataset...")

        tokenized = dataset.map(
            self.tokenize_function,
            batched=True,
            batch_size=batch_size,
            remove_columns=['source', 'target'],
            desc="Tokenizing",
            num_proc=1,  # Tokenizers are not thread-safe for parallel
        )

        tokenized.set_format('torch')
        return tokenized

    def decode_predictions(self, pred_ids: List[List[int]]) -> List[str]:
        """Decode model output token IDs to strings."""
        return self.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
