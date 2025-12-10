"""Format Anki notes for LLM fact-checking."""

import base64
import re
from pathlib import Path
from dataclasses import dataclass

import warnings
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

from anki_reader import AnkiNote


@dataclass
class FormattedNote:
    note_id: int
    note_type: str
    text_content: str
    images: list[dict]  # [{"filename": str, "base64": str, "mime_type": str}]
    content_preview: str


def strip_html(html: str) -> str:
    """Remove HTML tags and decode entities."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    return soup.get_text(separator=" ").strip()


def extract_cloze_content(text: str) -> str:
    """Convert cloze deletions to show the hidden content.

    {{c1::answer}} -> answer
    {{c1::answer::hint}} -> answer (hint)
    """
    # Pattern: {{c<number>::<answer>}} or {{c<number>::<answer>::<hint>}}
    def replace_cloze(match):
        parts = match.group(1).split("::")
        if len(parts) >= 2:
            answer = parts[1]
            if len(parts) >= 3:
                hint = parts[2]
                return f"{answer} (hint: {hint})"
            return answer
        return match.group(0)

    return re.sub(r"\{\{(c\d+::[^}]+)\}\}", replace_cloze, text)


def extract_image_references(html: str) -> list[str]:
    """Extract image filenames from HTML img tags."""
    if not html:
        return []

    soup = BeautifulSoup(html, "html.parser")
    images = []

    for img in soup.find_all("img"):
        src = img.get("src", "")
        if src:
            # Remove any path prefix, just get filename
            filename = Path(src).name
            images.append(filename)

    return images


def load_image_as_base64(media_folder: Path, filename: str) -> dict | None:
    """Load an image file and return base64 encoded data."""
    image_path = media_folder / filename

    if not image_path.exists():
        return None

    # Determine MIME type
    suffix = image_path.suffix.lower()
    mime_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".svg": "image/svg+xml",
    }
    mime_type = mime_types.get(suffix, "image/jpeg")

    try:
        with open(image_path, "rb") as f:
            data = base64.b64encode(f.read()).decode("utf-8")
        return {
            "filename": filename,
            "base64": data,
            "mime_type": mime_type,
        }
    except Exception:
        return None


def format_note(note: AnkiNote, media_folder: Path) -> FormattedNote:
    """Format an Anki note for LLM processing.

    Args:
        note: The AnkiNote to format
        media_folder: Path to Anki's collection.media folder

    Returns:
        FormattedNote with extracted text and images
    """
    text_parts = []
    all_images = []

    note_type_lower = note.note_type.lower()

    if "image occlusion" in note_type_lower:
        # Image Occlusion: primary content is in Image field
        # Occlusion field contains the mask/answer areas
        for field_name in ["Header", "Image", "Back Extra", "Comments"]:
            if field_name in note.fields:
                content = note.fields[field_name]
                if content:
                    # Extract images
                    img_refs = extract_image_references(content)
                    for img_ref in img_refs:
                        img_data = load_image_as_base64(media_folder, img_ref)
                        if img_data and img_data not in all_images:
                            all_images.append(img_data)

                    # Extract text
                    text = strip_html(content)
                    if text:
                        text_parts.append(f"{field_name}: {text}")

        # Also check Occlusion field for any text hints
        if "Occlusion" in note.fields:
            occlusion_text = strip_html(note.fields["Occlusion"])
            if occlusion_text:
                text_parts.append(f"Occlusion labels: {occlusion_text}")

    elif "cloze" in note_type_lower:
        # Cloze: Text field contains the main content with {{c1::...}}
        if "Text" in note.fields:
            raw_text = note.fields["Text"]
            # Extract images first
            img_refs = extract_image_references(raw_text)
            for img_ref in img_refs:
                img_data = load_image_as_base64(media_folder, img_ref)
                if img_data:
                    all_images.append(img_data)

            # Process cloze and strip HTML
            text = strip_html(raw_text)
            text = extract_cloze_content(text)
            text_parts.append(text)

        if "Extra" in note.fields:
            extra = strip_html(note.fields["Extra"])
            if extra:
                text_parts.append(f"Extra info: {extra}")

    else:
        # Basic or other types: Front/Back fields
        for field_name, label in [("Front", "Question"), ("Back", "Answer")]:
            if field_name in note.fields:
                content = note.fields[field_name]
                if content:
                    # Extract images
                    img_refs = extract_image_references(content)
                    for img_ref in img_refs:
                        img_data = load_image_as_base64(media_folder, img_ref)
                        if img_data:
                            all_images.append(img_data)

                    text = strip_html(content)
                    if text:
                        text_parts.append(f"{label}: {text}")

        # Check for other common fields
        for field_name in note.fields:
            if field_name not in ["Front", "Back"] and note.fields[field_name]:
                content = note.fields[field_name]
                img_refs = extract_image_references(content)
                for img_ref in img_refs:
                    img_data = load_image_as_base64(media_folder, img_ref)
                    if img_data:
                        all_images.append(img_data)

                text = strip_html(content)
                if text:
                    text_parts.append(f"{field_name}: {text}")

    full_text = "\n".join(text_parts)
    preview = full_text[:150] + "..." if len(full_text) > 150 else full_text

    return FormattedNote(
        note_id=note.id,
        note_type=note.note_type,
        text_content=full_text,
        images=all_images,
        content_preview=preview,
    )
