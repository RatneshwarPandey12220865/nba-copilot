"""Entry point: python -m nba.train (kept separate so the pickled model stays importable)."""
import json

from .propensity import train

if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
