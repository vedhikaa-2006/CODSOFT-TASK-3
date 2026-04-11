# utils/__init__.py

import json
import os

def load_vocab(path='utils/vocab.json'):
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return {}