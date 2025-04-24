# utils.py - Utility functions for PII masking and text processing

import re
import spacy
import pandas as pd
from datetime import datetime
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download necessary NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Load SpaCy models for English and German (for multilingual support)
try:
    nlp_en = spacy.load("en_core_web_sm")
except:
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
    nlp_en = spacy.load("en_core_web_sm")

try:
    nlp_de = spacy.load("de_core_news_sm")
except:
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "de_core_news_sm"])
    nlp_de = spacy.load("de_core_news_sm")

# Define regex patterns for different PII types
REGEX_PATTERNS = {
    "email": (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', "email"),
    "phone_number": (r'\b(?:\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b', "phone_number"),
    "dob": (r'\b(0[1-9]|[12]\d|3[01])/(0[1-9]|1[0-2])/\d{4}\b|\b\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b', "dob"),
    "aadhar_num": (r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b', "aadhar_num"),
    "credit_debit_no": (r'\b(?:\d{4}[\s-]?){4}\b', "credit_debit_no"),
    "cvv_no": (r'\bCVV\s*:?\s*\d{3,4}\b|\b\d{3,4}\s*\(CVV\)\b', "cvv_no"),
    "expiry_no": (r'\b(0[1-9]|1[0-2])/\d{2,4}\b|\bexp\s*:?\s*(0[1-9]|1[0-2])/\d{2,4}\b', "expiry_no"),
}

def detect_language(text):
    """Detect the language of the text (currently supports English and German)"""
    # Simple heuristic: count typical German words
    german_words = ['der', 'die', 'das', 'und', 'ist', 'ich', 'zu', 'sie', 'ein', 'nicht']
    words = text.lower().split()
    german_count = sum(1 for word in words if word in german_words)
    
    # If there are several German words, assume German
    if german_count > 2:
        return 'de'
    else:
        return 'en'

def extract_name_entities(text):
    """Extract person names using SpaCy NER"""
    entities = []
    
    # Detect language and use appropriate model
    lang = detect_language(text)
    if lang == 'de':
        doc = nlp_de(text)
    else:
        doc = nlp_en(text)
    
    # Extract person names
    for ent in doc.ents:
        if ent.label_ == "PERSON" or ent.label_ == "PER":
            entities.append({
                "start": ent.start_char,
                "end": ent.end_char,
                "entity_type": "full_name",
                "original_text": ent.text
            })
    
    return entities

def find_regex_matches(text):
    """Find matches for all regex patterns"""
    entities = []
    
    # Apply each regex pattern
    for pattern_name, (pattern, entity_type) in REGEX_PATTERNS.items():
        for match in re.finditer(pattern, text):
            entities.append({
                "start": match.start(),
                "end": match.end(),
                "entity_type": entity_type,
                "original_text": match.group()
            })
    
    return entities

def mask_pii(text):
    """Mask PII in the text"""
    # First, extract all entities
    name_entities = extract_name_entities(text)
    regex_entities = find_regex_matches(text)
    
    # Combine and sort by start position (in reverse to mask from end to start)
    all_entities = sorted(name_entities + regex_entities, key=lambda x: x["start"], reverse=True)
    
    # Remove overlapping entities (keeping the largest span)
    filtered_entities = []
    used_spans = set()
    
    for entity in all_entities:
        start, end = entity["start"], entity["end"]
        span_range = set(range(start, end))
        
        # Check if this span overlaps with any already processed span
        if not span_range.intersection(used_spans):
            filtered_entities.append(entity)
            used_spans.update(span_range)
    
    # Now mask the text (working from end to beginning to preserve indices)
    filtered_entities.sort(key=lambda x: x["start"], reverse=True)
    masked_text = text
    
    for entity in filtered_entities:
        start, end = entity["start"], entity["end"]
        entity_type = entity["entity_type"]
        masked_text = masked_text[:start] + f"[{entity_type}]" + masked_text[end:]
    
    # Sort entities by start position for returning (forward order)
    filtered_entities.sort(key=lambda x: x["start"])
    
    return masked_text, filtered_entities

def restore_pii(masked_text, entities):
    """Restore the original PII in a masked text (for reference, not used in main flow)"""
    restored_text = masked_text
    
    # Sort entities by start position (in reverse)
    sorted_entities = sorted(entities, key=lambda x: x["start"], reverse=True)
    
    # Replace each masked entity with its original value
    for entity in sorted_entities:
        entity_type = entity["entity_type"]
        original_text = entity["original_text"]
        placeholder = f"[{entity_type}]"
        
        # Find position of the placeholder
        placeholder_pos = restored_text.find(placeholder)
        if placeholder_pos != -1:
            restored_text = restored_text[:placeholder_pos] + original_text + restored_text[placeholder_pos + len(placeholder):]
    
    return restored_text

def preprocess_email(email_text):
    """Preprocess email text for classification"""
    # Convert to lowercase
    text = email_text.lower()
    
    # Remove special characters and numbers
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    
    # Join tokens back
    return ' '.join(tokens)