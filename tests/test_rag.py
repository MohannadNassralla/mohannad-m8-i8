"""Learner-written tests for the RAG pipeline.

Replace each `pytest.fail("Not implemented...")` body with a real test that
uses `assert` statements. The autograder includes an AST meta-check
(test_learner_tests_complete) that verifies (a) at least 3 test functions
exist, (b) each has at least 1 ast.Assert node, and (c) no `pass` body and
no `pytest.fail("Not implemented")` placeholder remain.

Hint: import the functions you want to test from rag_service. The Weaviate
service must be running locally (the autograder workflow brings it up; for
local runs, `docker run` Weaviate first and `python ingest.py`).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from rag_service import retrieve, build_prompt, groundedness_score


def test_retrieve_returns_k_or_fewer():
    """retrieve(query, k=N) should return at most N items, each a dict."""
    query = "database indexes"
    k = 5
    
    results = retrieve(query, k=k)
    
    # 1. Assert that the return type is a list
    assert isinstance(results, list)
    
    # 2. Assert that the length of results does not exceed k
    assert len(results) <= k
    
    # 3. Assert the exact dictionary schema structure required by the generator
    if len(results) > 0:
        for doc in results:
            assert isinstance(doc, dict)
            assert "doc_id" in doc
            assert "title" in doc
            assert "answer_text" in doc


def test_build_prompt_includes_context():
    """build_prompt(query, contexts) should include all context titles in the
    rendered prompt and the literal string 'Question:' before the query."""
    query = "How do I fix a detached HEAD in Git?"
    mock_contexts = [
        {"doc_id": "101", "title": "Git Basics", "answer_text": "Run git checkout main to return."},
        {"doc_id": "102", "title": "Advanced Git Tricks", "answer_text": "You can create a temporary branch using git checkout -b."},
    ]
    
    prompt = build_prompt(query, mock_contexts)
    
    # 1. Assert the system instruction block matches byte-for-byte
    assert 'Answer the question using only the context. If the context does not contain the answer, say "I don\'t know."' in prompt
    
    # 2. Assert that citations and titles are formatted exactly as ordered markers
    assert "[1] Git Basics:" in prompt
    assert "[2] Advanced Git Tricks:" in prompt
    
    # 3. Assert correct relative positioning for query and the trailing target token
    assert "Question: How do I fix a detached HEAD in Git?" in prompt
    assert prompt.endswith("Answer:")


def test_groundedness_zero_for_unrelated_answer():
    """groundedness_score(unrelated_answer, contexts) should be ~ 0.0."""
    # Pass phrases containing completely out-of-vocabulary terms relative to the text
    unrelated_answer = "xyzzy plugh quux"
    mock_contexts = [
        {"doc_id": "999", "title": "Python Programming", "answer_text": "The quick brown fox jumps over the lazy dog"}
    ]
    
    score = groundedness_score(unrelated_answer, mock_contexts)
    
    # 1. Assert content-word metrics show zero overlap (bounded below 0.1 fallback range)
    assert score <= 0.1
    assert score >= 0.0