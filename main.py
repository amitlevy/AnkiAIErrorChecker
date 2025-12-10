#!/usr/bin/env python3
"""Anki Factual Error Checker - Scan Anki cards for factual errors using Gemini."""

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

from anki_reader import read_all_notes
from card_formatter import format_note
from llm_checker import check_notes_batch, CheckResult, INPUT_PRICE_PER_M, OUTPUT_PRICE_PER_M


# Default paths
DEFAULT_ANKI_DB = Path.home() / ".local/share/Anki2/User 1/collection.anki2"
DEFAULT_MEDIA_FOLDER = Path.home() / ".local/share/Anki2/User 1/collection.media"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Scan Anki cards for factual errors using Gemini 3 Pro"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Test on 10 notes only",
    )
    parser.add_argument(
        "--limit", "-n",
        type=int,
        default=None,
        help="Limit number of notes to check (e.g., -n 100)",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Starting note index (0-based, default: 0)",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=None,
        help="Ending note index (exclusive, e.g., --start 500 --end 1000)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=30,
        help="Maximum concurrent API requests (default: 30)",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_ANKI_DB,
        help=f"Path to Anki collection.anki2 (default: {DEFAULT_ANKI_DB})",
    )
    parser.add_argument(
        "--media",
        type=Path,
        default=DEFAULT_MEDIA_FOLDER,
        help=f"Path to Anki media folder (default: {DEFAULT_MEDIA_FOLDER})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON file path (default: results/errors_TIMESTAMP.json)",
    )
    parser.add_argument(
        "--min-confidence",
        type=int,
        default=0,
        help="Only include errors with confidence >= this value (default: 0)",
    )
    return parser.parse_args()


class CostTracker:
    """Track token usage and costs in real-time."""

    def __init__(self):
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_cost = 0.0

    def add(self, usage):
        if usage:
            self.total_prompt_tokens += usage.prompt_tokens
            self.total_completion_tokens += usage.completion_tokens
            self.total_cost += usage.cost

    def format_cost(self) -> str:
        return f"${self.total_cost:.4f}"

    def format_tokens(self) -> str:
        return f"in:{self.total_prompt_tokens:,} out:{self.total_completion_tokens:,}"


async def main():
    load_dotenv()
    args = parse_args()

    # Check API key
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: OPENROUTER_API_KEY not set")
        print("Set it via: export OPENROUTER_API_KEY='your-key'")
        print("Or create a .env file with: OPENROUTER_API_KEY=your-key")
        sys.exit(1)

    # Check database exists
    if not args.db.exists():
        print(f"Error: Anki database not found at {args.db}")
        sys.exit(1)

    if not args.media.exists():
        print(f"Warning: Media folder not found at {args.media}")
        print("Image occlusion cards may not be processed correctly.")

    # Read notes
    print(f"Reading notes from {args.db}...")
    all_notes = await read_all_notes(args.db)
    total_notes_count = len(all_notes)
    print(f"Found {total_notes_count} notes")

    # Apply start/end/limit
    start = args.start
    end = args.end
    limit = args.limit

    if args.dry_run:
        limit = 10
        print(f"Dry run mode: processing only {limit} notes")

    # Slice notes based on start/end
    if end is not None:
        notes = all_notes[start:end]
        print(f"Processing notes {start} to {end} ({len(notes)} notes)")
    elif limit is not None:
        notes = all_notes[start:start + limit]
        print(f"Processing {limit} notes starting at index {start}")
    elif start > 0:
        notes = all_notes[start:]
        print(f"Processing notes from index {start} onwards ({len(notes)} notes)")
    else:
        notes = all_notes

    # Format notes
    print("Formatting notes for LLM...")
    formatted_notes = []
    for note in notes:
        formatted = format_note(note, args.media)
        formatted_notes.append(formatted)

    # Count notes with images
    notes_with_images = sum(1 for n in formatted_notes if n.images)
    print(f"  Text-only notes: {len(formatted_notes) - notes_with_images}")
    print(f"  Notes with images: {notes_with_images}")

    # Pricing info
    print(f"\nPricing: ${INPUT_PRICE_PER_M}/1M input, ${OUTPUT_PRICE_PER_M}/1M output tokens")
    print("(Gemini 3 Pro reasoning tokens count as output)")

    if not args.dry_run and not args.limit:
        print("\nPress Enter to continue or Ctrl+C to cancel...")
        try:
            input()
        except KeyboardInterrupt:
            print("\nCancelled")
            sys.exit(0)

    # Set up tracking
    cost_tracker = CostTracker()
    results: list[CheckResult] = []
    errors_found = 0

    # Create progress bar
    pbar = tqdm(total=len(formatted_notes), desc="Checking", unit="note")

    api_error_count = 0

    def on_result(result: CheckResult):
        nonlocal errors_found, api_error_count

        # Track cost
        cost_tracker.add(result.usage)

        # Track and print API errors
        if result.error_message:
            api_error_count += 1
            tqdm.write(f"[API ERROR] Note {result.note_id}: {result.error_message}")

        # Update progress bar postfix with live cost
        pbar.set_postfix_str(f"cost={cost_tracker.format_cost()} errs={errors_found} api_err={api_error_count}")

        # Print high-confidence errors immediately (100% only)
        if result.has_error and result.confidence == 100:
            errors_found += 1
            # Print above the progress bar
            tqdm.write(f"\n{'='*60}")
            tqdm.write(f"ERROR FOUND ({result.confidence}% confidence)")
            tqdm.write(f"  Type: {result.error_type}")
            tqdm.write(f"  Note ID: {result.note_id}")
            tqdm.write(f"  Content: {result.content_preview}")
            tqdm.write(f"  Issue: {result.explanation}")
            tqdm.write(f"{'='*60}\n")

    def on_progress(_, __):
        pbar.update(1)

    # Run the batch
    print(f"\nChecking {len(formatted_notes)} notes with Gemini 3 Pro...")
    print("Errors with 100% confidence will be printed as found...\n")

    results = await check_notes_batch(
        formatted_notes,
        api_key,
        concurrency=args.concurrency,
        progress_callback=on_progress,
        result_callback=on_result,
    )

    pbar.close()

    # Process results
    all_errors = [r for r in results if r.has_error and r.confidence >= args.min_confidence]
    api_errors = [r for r in results if r.error_message]

    # Sort by confidence (highest first)
    all_errors.sort(key=lambda x: x.confidence, reverse=True)

    # Prepare output
    output_data = {
        "scan_date": datetime.now().isoformat(),
        "total_notes": len(notes),
        "notes_checked": len(formatted_notes),
        "errors_found": len(all_errors),
        "api_errors": len(api_errors),
        "dry_run": args.dry_run,
        "limit": limit,
        "token_usage": {
            "prompt_tokens": cost_tracker.total_prompt_tokens,
            "completion_tokens": cost_tracker.total_completion_tokens,
            "total_cost_usd": round(cost_tracker.total_cost, 6),
        },
        "errors": [
            {
                "note_id": e.note_id,
                "note_type": e.note_type,
                "content_preview": e.content_preview,
                "error_type": e.error_type,
                "explanation": e.explanation,
                "confidence": e.confidence,
            }
            for e in all_errors
        ],
    }

    if api_errors:
        output_data["api_error_details"] = [
            {
                "note_id": e.note_id,
                "error": e.error_message,
            }
            for e in api_errors[:10]  # Limit to first 10
        ]

    # Save results
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    if args.output:
        output_path = args.output
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_dir / f"errors_{timestamp}.json"

    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nResults saved to {output_path}")

    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"  Notes checked: {len(formatted_notes)}")
    print(f"  Potential errors: {len(all_errors)}")
    if api_errors:
        print(f"  API errors: {len(api_errors)}")
    print(f"\n  Token usage:")
    print(f"    Input:  {cost_tracker.total_prompt_tokens:,} tokens")
    print(f"    Output: {cost_tracker.total_completion_tokens:,} tokens")
    print(f"    TOTAL COST: {cost_tracker.format_cost()}")

    if limit and len(formatted_notes) < total_notes_count:
        # Extrapolate cost for full run
        cost_per_note = cost_tracker.total_cost / len(formatted_notes) if formatted_notes else 0
        full_cost = cost_per_note * total_notes_count
        print(f"\n  Estimated full scan cost ({total_notes_count} notes): ${full_cost:.2f}")

    # Print top errors
    if all_errors:
        print(f"\n{'='*60}")
        print("TOP ERRORS BY CONFIDENCE")
        print("="*60)
        for i, error in enumerate(all_errors[:10], 1):
            print(f"\n{i}. [{error.confidence}%] {error.error_type}")
            print(f"   {error.content_preview}")
            print(f"   -> {error.explanation}")

        if len(all_errors) > 10:
            print(f"\n... and {len(all_errors) - 10} more errors in {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
