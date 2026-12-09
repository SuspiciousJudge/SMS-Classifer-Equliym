"""Shared feature extraction used by training, prediction, and the API."""

import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class TextFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = []
        for text in X:
            length = len(text)
            n_digits = sum(c.isdigit() for c in text)
            n_upper = sum(c.isupper() for c in text)
            n_special = sum(not c.isalnum() and not c.isspace() for c in text)
            has_url = int(bool(re.search(r"http|www\.|\.com|\.co\.uk", text, re.I)))
            has_phone = int(bool(re.search(r"\b\d{5,}\b", text)))
            n_exclaim = text.count("!")
            n_caps_words = len(re.findall(r"\b[A-Z]{2,}\b", text))
            upper_ratio = n_upper / max(length, 1)
            digit_ratio = n_digits / max(length, 1)
            result.append([length, n_digits, n_upper, n_special, has_url,
                           has_phone, n_exclaim, n_caps_words, upper_ratio, digit_ratio])
        return np.array(result)
