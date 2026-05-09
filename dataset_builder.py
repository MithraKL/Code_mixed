import pandas as pd
from datasets import load_dataset
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate
import random

# Hindi -> Hinglish converter
def hindi_to_hinglish(text):
    try:
        return transliterate(text, sanscript.DEVANAGARI, sanscript.ITRANS)
    except:
        return text

def create_codemixed_sentence(hindi, english):
    hinglish = hindi_to_hinglish(hindi)

    # randomly mix english words into hinglish sentence
    eng_words = english.split()
    hin_words = hinglish.split()

    mixed = []
    for w in hin_words:
        if random.random() < 0.3:
            mixed.append(random.choice(eng_words))
        else:
            mixed.append(w)

    return " ".join(mixed)

print("Downloading IIT Bombay dataset...")
dataset = load_dataset("cfilt/iitb-english-hindi")

train = dataset["train"].select(range(20000))  # keep small first

sources = []
targets = []

for row in train:
    hindi = row["translation"]["hi"]
    english = row["translation"]["en"]

    codemixed = create_codemixed_sentence(hindi, english)

    sources.append(codemixed)
    targets.append(english)

df = pd.DataFrame({"source": sources, "target": targets})
df.to_csv("real_codemixed_dataset.csv", index=False)

print("Dataset created! Saved as real_codemixed_dataset.csv")
