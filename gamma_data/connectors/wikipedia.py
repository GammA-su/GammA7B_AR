"""Wikipedia dump reader/connector."""

from __future__ import annotations

import bz2
import logging
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator, Optional

try:
    import mwparserfromhell
    HAS_MWPARSER = True
except ImportError:
    HAS_MWPARSER = False

from gamma_data.schema import NormalizedDoc

logger = logging.getLogger(__name__)


class WikipediaConnector:
    """
    Pluggable Wikipedia dump reader.
    
    Features:
    - Accepts local path to dump file (no hardcoded paths)
    - Parses XML with mwparserfromhell for wikitext→plaintext
    - Supports future updates by pointing to new dump
    - Extracts article title, text, revision timestamp
    
    Supported formats:
    - .xml (uncompressed)
    - .xml.bz2 (bzip2 compressed)
    """
    
    DOMAIN = "reference"
    SOURCE = "wikipedia"
    LICENSE_TAG = "CC-BY-SA-3.0"
    
    # Namespaces to include (0 = articles)
    INCLUDE_NAMESPACES = {0}
    
    # Regex patterns for cleanup
    _REF_PATTERN = re.compile(r'<ref[^>]*>.*?</ref>', re.DOTALL | re.IGNORECASE)
    _TAG_PATTERN = re.compile(r'<[^>]+>')
    _WHITESPACE_PATTERN = re.compile(r'\s+')
    
    def __init__(
        self,
        dump_path: str | Path,
        min_text_length: int = 100,
        language: str = "en",
        include_redirects: bool = False,
    ):
        """
        Initialize the Wikipedia connector.
        
        Args:
            dump_path: Path to Wikipedia dump file (.xml or .xml.bz2)
            min_text_length: Minimum text length after parsing (chars)
            language: Language code for metadata
            include_redirects: Whether to include redirect pages
        """
        self.dump_path = Path(dump_path)
        self.min_text_length = min_text_length
        self.language = language
        self.include_redirects = include_redirects
        
        if not self.dump_path.exists():
            raise FileNotFoundError(f"Wikipedia dump not found: {self.dump_path}")
        
        if not HAS_MWPARSER:
            logger.warning(
                "mwparserfromhell not installed. "
                "Wikitext will be converted with basic regex only."
            )
    
    def _open_dump(self):
        """Open dump file (handles bz2 compression)."""
        if self.dump_path.suffix == ".bz2" or str(self.dump_path).endswith(".xml.bz2"):
            return bz2.open(self.dump_path, "rt", encoding="utf-8")
        else:
            return open(self.dump_path, "r", encoding="utf-8")
    
    def _wikitext_to_text(self, wikitext: str) -> str:
        """Convert wikitext to plain text."""
        if HAS_MWPARSER:
            try:
                parsed = mwparserfromhell.parse(wikitext)
                text = parsed.strip_code()
            except Exception:
                # Fallback to regex on parse error
                text = self._regex_cleanup(wikitext)
        else:
            text = self._regex_cleanup(wikitext)
        
        # Additional cleanup
        text = self._REF_PATTERN.sub('', text)
        text = self._TAG_PATTERN.sub('', text)
        text = self._WHITESPACE_PATTERN.sub(' ', text)
        
        return text.strip()
    
    def _regex_cleanup(self, wikitext: str) -> str:
        """Basic wikitext cleanup using regex."""
        text = wikitext
        
        # Remove templates {{...}}
        text = re.sub(r'\{\{[^}]+\}\}', '', text)
        
        # Remove categories [[Category:...]]
        text = re.sub(r'\[\[Category:[^\]]+\]\]', '', text, flags=re.IGNORECASE)
        
        # Convert links [[text|display]] or [[text]] to display/text
        text = re.sub(r'\[\[([^|\]]+\|)?([^\]]+)\]\]', r'\2', text)
        
        # Remove headings markup but keep text
        text = re.sub(r'={2,}([^=]+)={2,}', r'\1', text)
        
        # Remove bold/italic markup
        text = re.sub(r"'{2,}", '', text)
        
        return text
    
    def _is_redirect(self, text: str) -> bool:
        """Check if text is a redirect page."""
        return text.strip().lower().startswith("#redirect")
    
    def _parse_page(self, elem: ET.Element) -> Optional[NormalizedDoc]:
        """Parse a page element into a NormalizedDoc."""
        # Extract namespace
        ns_elem = elem.find("{http://www.mediawiki.org/xml/export-0.10/}ns")
        if ns_elem is not None:
            try:
                ns = int(ns_elem.text)
                if ns not in self.INCLUDE_NAMESPACES:
                    return None
            except (ValueError, TypeError):
                pass
        
        # Extract title
        title_elem = elem.find("{http://www.mediawiki.org/xml/export-0.10/}title")
        title = title_elem.text if title_elem is not None else ""
        
        # Get revision
        revision = elem.find("{http://www.mediawiki.org/xml/export-0.10/}revision")
        if revision is None:
            return None
        
        # Extract text
        text_elem = revision.find("{http://www.mediawiki.org/xml/export-0.10/}text")
        if text_elem is None or not text_elem.text:
            return None
        
        wikitext = text_elem.text
        
        # Skip redirects if configured
        if not self.include_redirects and self._is_redirect(wikitext):
            return None
        
        # Convert wikitext to plain text
        text = self._wikitext_to_text(wikitext)
        
        # Skip if too short
        if len(text) < self.min_text_length:
            return None
        
        # Extract timestamp
        timestamp_elem = revision.find("{http://www.mediawiki.org/xml/export-0.10/}timestamp")
        timestamp = timestamp_elem.text if timestamp_elem is not None else None
        
        # Extract revision ID
        rev_id_elem = revision.find("{http://www.mediawiki.org/xml/export-0.10/}id")
        rev_id = rev_id_elem.text if rev_id_elem is not None else None
        
        return NormalizedDoc.create(
            text=text,
            source=self.SOURCE,
            domain=self.DOMAIN,
            created_at=timestamp,
            license_tag=self.LICENSE_TAG,
            meta={
                "title": title,
                "revision_id": rev_id,
                "language": self.language,
            },
        )
    
    def __iter__(self) -> Iterator[NormalizedDoc]:
        """Iterate over Wikipedia articles."""
        logger.info(f"Starting Wikipedia dump parsing: {self.dump_path}")
        
        with self._open_dump() as f:
            # Use iterparse for memory-efficient parsing
            context = ET.iterparse(f, events=("end",))
            
            for event, elem in context:
                if elem.tag == "{http://www.mediawiki.org/xml/export-0.10/}page":
                    doc = self._parse_page(elem)
                    if doc is not None:
                        yield doc
                    
                    # Clear element to free memory
                    elem.clear()
    
    def stream(self, max_docs: Optional[int] = None) -> Iterator[NormalizedDoc]:
        """Stream documents with optional limit."""
        count = 0
        for doc in self:
            yield doc
            count += 1
            if max_docs is not None and count >= max_docs:
                break
            if count % 10000 == 0:
                logger.info(f"Processed {count} Wikipedia articles")


def create_wikipedia_connector(
    dump_path: str | Path,
    **kwargs,
) -> WikipediaConnector:
    """
    Factory function for creating Wikipedia connectors.
    
    This allows pluggable dump sources - just point to a new dump file
    to update the Wikipedia data.
    """
    return WikipediaConnector(dump_path, **kwargs)
