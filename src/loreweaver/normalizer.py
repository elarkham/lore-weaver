# src/loreweaver/normalizer.py
import unicodedata
import html
from pathlib import Path
from bs4 import BeautifulSoup, NavigableString
from rich import print

def normalize_html_file(source_path: Path, destination_path: Path):
    """
    Reads a source HTML file, ensures every <p> tag has a unique, sequential ID,
    cleans up HTML entities, normalizes Unicode, and writes the modified HTML
    content to the destination path. All other tags (h2, div, etc.) are preserved.
    Image tags and empty paragraphs (with br tags) are preserved.
    """
    print(f"  ✨ Normalizing HTML for {source_path.name}...")

    if not source_path.exists():
        raise FileNotFoundError(f"Source HTML file not found: {source_path}")

    with open(source_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Parse the entire document
    soup = BeautifulSoup(content, 'html.parser')

    # Remove only truly empty headers (not paragraphs, as they might contain br or img)
    for tag in soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6']):
        # Check if header is truly empty (no text, no img, no br)
        if not tag.get_text(strip=True) and not tag.find_all(['img', 'br']):
            tag.decompose()

    # Remove unnecessary tags that might waste tokens
    for tag in soup.find_all(['script', 'style', 'meta', 'link']):
        tag.decompose()

    # Remove HTML comments
    for comment in soup.find_all(string=lambda text: isinstance(text, type(soup.new_string('')))):
        if str(comment).startswith('<!--'):
            comment.extract()

    # Add IDs to headers
    for level in range(1, 7):  # h1 through h6
        headers = soup.find_all(f'h{level}')
        for i, header in enumerate(headers, start=1):
            header['id'] = f"h{level}-{i}"
            # Remove unnecessary attributes
            allowed_attrs = ['id', 'class']
            for attr in list(header.attrs.keys()):
                if attr not in allowed_attrs:
                    del header[attr]
            # Normalize text content
            _normalize_text_content(header)

    # Find all paragraph tags within the document
    paragraphs = soup.find_all('p')

    # Modify the tags IN-PLACE within the soup object
    for i, p_tag in enumerate(paragraphs, start=1):
        # Assign a sequential ID, overwriting any existing one for consistency
        p_tag['id'] = f"p{i}"

        # Remove unnecessary attributes (keep only id, class)
        allowed_attrs = ['id', 'class']
        for attr in list(p_tag.attrs.keys()):
            if attr not in allowed_attrs:
                del p_tag[attr]

        # Clean up the text content (but preserve img and br tags)
        _normalize_text_content(p_tag)

        # Clean up img tag attributes within p tags
        for img in p_tag.find_all('img'):
            # Keep only essential img attributes
            allowed_img_attrs = ['src', 'alt', 'border', 'width', 'height', 'class', 'id']
            for attr in list(img.attrs.keys()):
                if attr not in allowed_img_attrs:
                    del img[attr]

    # Also handle standalone img tags (not in p tags)
    for img in soup.find_all('img'):
        # Keep only essential img attributes
        allowed_img_attrs = ['src', 'alt', 'border', 'width', 'height', 'class', 'id']
        for attr in list(img.attrs.keys()):
            if attr not in allowed_img_attrs:
                del img[attr]

    # Also clean up text in other tags (div, span, etc.)
    for tag in soup.find_all(text=False):  # All tags
        if tag.name not in ['script', 'style', 'p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'img', 'br', 'hr']:
            _normalize_text_content(tag)

    # Ensure the destination directory exists
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    # Write the entire modified soup object back to a file
    with open(destination_path, 'w', encoding='utf-8') as f:
        f.write(str(soup))

    print(f"  ✅ Full normalized HTML saved to [green]{destination_path.relative_to(destination_path.parent.parent)}[/green]")


def _normalize_text_content(tag):
    """Helper function to normalize text within a tag while preserving img and br tags."""
    # Process all text nodes in the tag
    for content in tag.find_all(text=True):  # Find all text nodes
        # Skip text inside script or style tags (should already be removed, but just in case)
        if content.parent.name in ['script', 'style']:
            continue

        if isinstance(content, NavigableString):
            text = str(content)

            # Decode any remaining HTML entities (&lt; &gt; &amp; etc.)
            text = html.unescape(text)

            # Replace various space characters with regular spaces
            text = text.replace('\xa0', ' ')   # nbsp
            text = text.replace('\u00a0', ' ')  # nbsp unicode
            text = text.replace('\u2009', ' ')  # thin space
            text = text.replace('\u200b', '')   # zero-width space (remove entirely)
            text = text.replace('\ufeff', '')   # zero-width no-break space (BOM)
            text = text.replace('\t', ' ')      # tabs to spaces

            # Normalize Unicode to NFC form
            text = unicodedata.normalize('NFC', text)

            # Clean up line breaks (replace with spaces)
            text = text.replace('\r\n', ' ').replace('\n', ' ').replace('\r', ' ')

            # Clean up excessive whitespace
            text = ' '.join(text.split())

            # Only replace if the text has changed or is not just whitespace
            # This preserves empty text nodes between tags
            if text or content.strip():
                content.replace_with(text)
