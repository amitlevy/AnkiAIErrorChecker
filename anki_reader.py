"""Read notes from Anki SQLite database."""

import aiosqlite
from dataclasses import dataclass
from pathlib import Path


FIELD_SEPARATOR = "\x1f"  # ASCII unit separator used by Anki


@dataclass
class AnkiNote:
    id: int
    guid: str
    note_type: str
    note_type_id: int
    fields: dict[str, str]
    tags: list[str]


async def get_field_names(db: aiosqlite.Connection, note_type_id: int) -> list[str]:
    """Get ordered field names for a note type."""
    cursor = await db.execute(
        "SELECT name FROM fields WHERE ntid = ? ORDER BY ord",
        (note_type_id,)
    )
    rows = await cursor.fetchall()
    return [row[0] for row in rows]


async def read_all_notes(db_path: str | Path) -> list[AnkiNote]:
    """Read all notes from an Anki collection database.

    Args:
        db_path: Path to collection.anki2 file

    Returns:
        List of AnkiNote objects with parsed fields
    """
    notes = []
    field_names_cache: dict[int, list[str]] = {}

    async with aiosqlite.connect(db_path) as db:
        # Get all notes with their note type names
        cursor = await db.execute("""
            SELECT n.id, n.guid, n.mid, n.flds, n.tags, nt.name
            FROM notes n
            JOIN notetypes nt ON n.mid = nt.id
        """)

        rows = await cursor.fetchall()

        for row in rows:
            note_id, guid, note_type_id, flds, tags, note_type_name = row

            # Get field names (cached)
            if note_type_id not in field_names_cache:
                field_names_cache[note_type_id] = await get_field_names(db, note_type_id)

            field_names = field_names_cache[note_type_id]
            field_values = flds.split(FIELD_SEPARATOR)

            # Create field dict
            fields = {}
            for i, name in enumerate(field_names):
                if i < len(field_values):
                    fields[name] = field_values[i]
                else:
                    fields[name] = ""

            # Parse tags
            tag_list = tags.strip().split() if tags.strip() else []

            notes.append(AnkiNote(
                id=note_id,
                guid=guid,
                note_type=note_type_name,
                note_type_id=note_type_id,
                fields=fields,
                tags=tag_list,
            ))

    return notes


async def get_note_count(db_path: str | Path) -> int:
    """Get total number of notes in the database."""
    async with aiosqlite.connect(db_path) as db:
        cursor = await db.execute("SELECT COUNT(*) FROM notes")
        row = await cursor.fetchone()
        return row[0] if row else 0
