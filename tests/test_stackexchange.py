"""Tests for StackExchange parser."""

from gamma_data.connectors.stackexchange import parse_xml_snippet, StackExchangeConnector
from gamma_data.schema import NormalizedDoc


SAMPLE_XML = """<?xml version="1.0" encoding="utf-8"?>
<posts>
  <row Id="1" PostTypeId="1" Score="10" 
       Title="How to parse XML in Python?"
       Body="&lt;p&gt;What is the best way to parse XML?&lt;/p&gt;"
       Tags="&lt;python&gt;&lt;xml&gt;"
       CreationDate="2024-01-01T10:00:00" />
  <row Id="2" PostTypeId="2" ParentId="1" Score="5"
       Body="&lt;p&gt;Use lxml or ElementTree.&lt;/p&gt;"
       CreationDate="2024-01-01T11:00:00" />
  <row Id="3" PostTypeId="1" Score="2"
       Title="Another question"
       Body="&lt;p&gt;Short content here&lt;/p&gt;"
       CreationDate="2024-01-02T10:00:00" />
</posts>
"""


def test_parse_xml_snippet():
    """Test parsing raw XML snippet."""
    posts = parse_xml_snippet(SAMPLE_XML)
    
    assert len(posts) == 3
    assert posts[0]["Id"] == "1"
    assert posts[0]["PostTypeId"] == "1"
    assert posts[0]["Title"] == "How to parse XML in Python?"
    assert posts[1]["ParentId"] == "1"


def test_parse_xml_structure():
    """Test parsing preserves all attributes."""
    posts = parse_xml_snippet(SAMPLE_XML)
    
    question = posts[0]
    assert "Id" in question
    assert "PostTypeId" in question
    assert "Score" in question
    assert "Title" in question
    assert "Body" in question
    assert "Tags" in question
    assert "CreationDate" in question


def test_html_to_text():
    """Test HTML entity conversion."""
    import tempfile
    from pathlib import Path
    
    # Write sample XML to temp file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.xml', delete=False) as f:
        f.write(SAMPLE_XML)
        f.flush()
        
        connector = StackExchangeConnector(
            f.name,
            site_name="test",
            min_text_length=1,
            combine_qa=False
        )
        
        docs = list(connector)
    
    # Check HTML was converted
    assert len(docs) >= 1
    question_doc = docs[0]
    assert "<p>" not in question_doc.text
    assert "parse XML" in question_doc.text or "XML" in question_doc.text


def test_qa_combination():
    """Test Q+A combination mode."""
    import tempfile
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.xml', delete=False) as f:
        f.write(SAMPLE_XML)
        f.flush()
        
        connector = StackExchangeConnector(
            f.name,
            site_name="test",
            min_text_length=1,
            combine_qa=True
        )
        
        docs = list(connector)
    
    # Should have 2 questions (one with answer, one without)
    assert len(docs) == 2
    
    # First doc should include the answer
    combined = docs[0]
    assert "Question:" in combined.text
    assert "Answer:" in combined.text


def test_normalized_doc_output():
    """Test output is proper NormalizedDoc."""
    import tempfile
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.xml', delete=False) as f:
        f.write(SAMPLE_XML)
        f.flush()
        
        connector = StackExchangeConnector(f.name, site_name="test", min_text_length=1)
        docs = list(connector)
    
    for doc in docs:
        assert isinstance(doc, NormalizedDoc)
        assert doc.domain == "forums_qa"
        assert "stackexchange" in doc.source
        assert doc.license_tag == "CC-BY-SA-4.0"
        assert doc.doc_id is not None
