#!/usr/bin/env python3
"""Print a new Fernet key for the optional LEARNING_KEY secret (encrypts learning data).

python scripts/generate_learning_key.py
# then add it as the GitHub Actions secret LEARNING_KEY. Losing it = retrain from scratch.
"""

from cryptography.fernet import Fernet

if __name__ == "__main__":
    print(Fernet.generate_key().decode())
