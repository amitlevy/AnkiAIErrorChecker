# Anki Error Checker

Scan Anki flashcards for factual, logical, and mathematical errors using Gemini 3 Pro.

## Warnings

**Cost**: Processing ~5,000 cards (3,000 notes) costed me approximately **$35 USD**. Start with `--dry-run` to test on 10 notes first, cost estimate might not be reliable, check OpenRouter.

**False positives**: The model may flag quoted text, intentional simplifications, or recent information. Review flagged cards manually.

## Setup

1. Install dependencies: `pip install -r requirements.txt`
2. Set API key: `export OPENROUTER_API_KEY='your-key'`

## Usage

```bash
python main.py --dry-run      # Test on 10 notes
python main.py --limit 100    # Check 100 notes
python main.py                # Full scan
```

Run `python main.py --help` for all options.
