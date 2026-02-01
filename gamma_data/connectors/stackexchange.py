"""Stack Exchange dump parser/connector."""

from __future__ import annotations

import html
import logging
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator, Optional

try:
    import py7zr
    HAS_7Z = True
except ImportError:
    HAS_7Z = False

from bs4 import BeautifulSoup

from gamma_data.schema import NormalizedDoc

logger = logging.getLogger(__name__)


class StackExchangeConnector:
    """
    Stack Exchange dump parser/connector.
    
    Features:
    - Consumes local .7z or extracted .xml files
    - Parses Posts.xml with incremental XML parsing (low memory)
    - Normalizes Q+A pairs into coherent documents
    - Handles HTML→text conversion
    - Provides tooling, not automatic download
    
    Note: Stack Exchange data is licensed under CC-BY-SA.
    """
    
    DOMAIN = "forums_qa"
    LICENSE_TAG = "CC-BY-SA-4.0"
    
    # Post types
    POST_TYPE_QUESTION = "1"
    POST_TYPE_ANSWER = "2"
    
    def __init__(
        self,
        dump_path: str | Path,
        site_name: Optional[str] = None,
        min_score: int = 0,
        min_text_length: int = 50,
        combine_qa: bool = True,
        max_answers_per_question: int = 5,
    ):
        """
        Initialize the connector.
        
        Args:
            dump_path: Path to Posts.xml or .7z archive
            site_name: Name of the SE site (e.g., "stackoverflow", "math")
            min_score: Minimum post score to include
            min_text_length: Minimum text length after HTML stripping
            combine_qa: If True, combine questions with top answers
            max_answers_per_question: Max answers to include per question
        """
        self.dump_path = Path(dump_path)
        self.site_name = site_name or self._infer_site_name()
        self.min_score = min_score
        self.min_text_length = min_text_length
        self.combine_qa = combine_qa
        self.max_answers_per_question = max_answers_per_question
        
        if not self.dump_path.exists():
            raise FileNotFoundError(f"Stack Exchange dump not found: {self.dump_path}")
        
        self._is_archive = self.dump_path.suffix == ".7z"
        if self._is_archive and not HAS_7Z:
            raise ImportError("py7zr is required to read .7z archives. Install with: pip install py7zr")
    
    def _infer_site_name(self) -> str:
        """Infer site name from dump path."""
        name = self.dump_path.stem.lower()
        # Remove common suffixes
        for suffix in [".stackexchange.com", ".7z", "_posts", "-posts"]:
            name = name.replace(suffix, "")
        return name or "stackexchange"
    
    def _html_to_text(self, html_content: str) -> str:
        """Convert HTML to plain text."""
        if not html_content:
            return ""
        
        # Decode HTML entities
        text = html.unescape(html_content)
        
        # Use BeautifulSoup for robust HTML parsing
        soup = BeautifulSoup(text, "lxml")
        
        # Extract text, preserving some structure
        text = soup.get_text(separator="\n")
        
        # Clean up whitespace
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)
        
        return text.strip()
    
    def _format_qa_document(
        self,
        question: dict,
        answers: list[dict],
    ) -> str:
        """Format question and answers into a coherent document."""
        parts = []
        
        # Question title and body
        title = question.get("Title", "")
        body = self._html_to_text(question.get("Body", ""))
        
        if title:
            parts.append(f"Question: {title}")
        if body:
            parts.append(body)
        
        # Tags
        tags = question.get("Tags", "")
        if tags:
            # Tags are stored as <tag1><tag2>...
            tag_list = re.findall(r'<([^>]+)>', tags)
            if tag_list:
                parts.append(f"Tags: {', '.join(tag_list)}")
        
        # Answers
        if answers:
            parts.append("\n---\n")
            for i, answer in enumerate(answers, 1):
                answer_text = self._html_to_text(answer.get("Body", ""))
                if answer_text:
                    if len(answers) > 1:
                        parts.append(f"Answer {i}:")
                    else:
                        parts.append("Answer:")
                    parts.append(answer_text)
                    if i < len(answers):
                        parts.append("")
        
        return "\n\n".join(parts)
    
    def _parse_post(self, elem: ET.Element) -> Optional[dict]:
        """Parse a post element into a dictionary."""
        post = dict(elem.attrib)
        
        # Check score threshold
        try:
            score = int(post.get("Score", 0))
            if score < self.min_score:
                return None
        except ValueError:
            pass
        
        return post
    
    def _open_xml(self):
        """Open Posts.xml file (from archive or direct)."""
        if self._is_archive:
            with py7zr.SevenZipFile(self.dump_path, 'r') as archive:
                # Find Posts.xml in archive
                filenames = archive.getnames()
                posts_file = None
                for name in filenames:
                    if name.lower() == "posts.xml":
                        posts_file = name
                        break
                
                if posts_file is None:
                    raise ValueError(f"Posts.xml not found in archive: {self.dump_path}")
                
                # Extract and return file-like object
                archive.extract(targets=[posts_file])
                return open(posts_file, "r", encoding="utf-8")
        else:
            return open(self.dump_path, "r", encoding="utf-8")
    
    def _iter_posts_simple(self) -> Iterator[NormalizedDoc]:
        """Simple iteration: yield each post as a separate document."""
        with self._open_xml() as f:
            for event, elem in ET.iterparse(f, events=("end",)):
                if elem.tag == "row":
                    post = self._parse_post(elem)
                    if post is None:
                        elem.clear()
                        continue
                    
                    post_type = post.get("PostTypeId")
                    
                    # Format text based on post type
                    if post_type == self.POST_TYPE_QUESTION:
                        title = post.get("Title", "")
                        body = self._html_to_text(post.get("Body", ""))
                        text = f"{title}\n\n{body}" if title else body
                    else:
                        text = self._html_to_text(post.get("Body", ""))
                    
                    if len(text) < self.min_text_length:
                        elem.clear()
                        continue
                    
                    yield NormalizedDoc.create(
                        text=text,
                        source=f"stackexchange_{self.site_name}",
                        domain=self.DOMAIN,
                        created_at=post.get("CreationDate"),
                        license_tag=self.LICENSE_TAG,
                        meta={
                            "post_id": post.get("Id"),
                            "post_type": "question" if post_type == self.POST_TYPE_QUESTION else "answer",
                            "score": post.get("Score"),
                            "site": self.site_name,
                        },
                    )
                    
                    elem.clear()
    
    def _iter_posts_combined(self) -> Iterator[NormalizedDoc]:
        """
        Combined iteration: yield Q+A pairs as single documents.
        
        This requires two passes or loading questions into memory.
        For large dumps, use the simple mode instead.
        """
        logger.info("Loading questions into memory for Q+A combination...")
        
        questions = {}  # parent_id -> question
        answers_by_parent = {}  # parent_id -> list of answers
        
        # First pass: collect questions and answers
        with self._open_xml() as f:
            for event, elem in ET.iterparse(f, events=("end",)):
                if elem.tag == "row":
                    post = self._parse_post(elem)
                    if post is None:
                        elem.clear()
                        continue
                    
                    post_type = post.get("PostTypeId")
                    post_id = post.get("Id")
                    
                    if post_type == self.POST_TYPE_QUESTION:
                        questions[post_id] = post
                    elif post_type == self.POST_TYPE_ANSWER:
                        parent_id = post.get("ParentId")
                        if parent_id:
                            if parent_id not in answers_by_parent:
                                answers_by_parent[parent_id] = []
                            answers_by_parent[parent_id].append(post)
                    
                    elem.clear()
        
        logger.info(f"Loaded {len(questions)} questions, {sum(len(a) for a in answers_by_parent.values())} answers")
        
        # Second pass: yield combined documents
        for q_id, question in questions.items():
            answers = answers_by_parent.get(q_id, [])
            
            # Sort answers by score (descending)
            answers.sort(key=lambda a: int(a.get("Score", 0)), reverse=True)
            answers = answers[:self.max_answers_per_question]
            
            # Format combined document
            text = self._format_qa_document(question, answers)
            
            if len(text) < self.min_text_length:
                continue
            
            yield NormalizedDoc.create(
                text=text,
                source=f"stackexchange_{self.site_name}",
                domain=self.DOMAIN,
                created_at=question.get("CreationDate"),
                license_tag=self.LICENSE_TAG,
                meta={
                    "question_id": q_id,
                    "num_answers": len(answers),
                    "site": self.site_name,
                    "tags": question.get("Tags", ""),
                },
            )
    
    def __iter__(self) -> Iterator[NormalizedDoc]:
        """Iterate over Stack Exchange documents."""
        if self.combine_qa:
            yield from self._iter_posts_combined()
        else:
            yield from self._iter_posts_simple()
    
    def stream(self, max_docs: Optional[int] = None) -> Iterator[NormalizedDoc]:
        """Stream documents with optional limit."""
        count = 0
        for doc in self:
            yield doc
            count += 1
            if max_docs is not None and count >= max_docs:
                break


def parse_xml_snippet(xml_content: str) -> list[dict]:
    """
    Parse a small XML snippet for testing.
    
    Args:
        xml_content: XML string with <posts><row.../></posts> structure
        
    Returns:
        List of post dictionaries
    """
    posts = []
    root = ET.fromstring(xml_content)
    
    for elem in root.findall(".//row"):
        posts.append(dict(elem.attrib))
    
    return posts
