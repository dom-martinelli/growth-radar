"""
rag/retriever.py — Population-aware, recency-weighted evidence retrieval.

This is where the equity logic lives.

Given a PatientContext, it builds a retrieval query that:
  1. Targets the patient's specific disorder(s) of concern
  2. Boosts chunks tagged for the patient's demographic group
  3. Applies recency weighting (2020+ papers weighted higher)
  4. Returns ranked chunks ready for the LLM context window

Why not just use similarity search?
  Standard cosine similarity retrieves "most similar" text — but "most similar"
  tends to mean "most common in training data," which skews toward white
  European populations. By re-ranking with population and recency metadata,
  we surface underrepresented evidence that is *most relevant to this patient*,
  which is the entire equity thesis of the system.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema import Document

from config import (
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION,
    EMBEDDING_MODEL,
    TOP_K_CHUNKS,
    RECENCY_WEIGHT,
)


@dataclass
class RetrievedChunk:
    """A single retrieved evidence chunk with its scoring breakdown."""
    text: str
    source: str
    title: str
    publication_year: int
    evidence_level: str
    disorder_tags: list[str]
    population_tags: list[str]
    similarity_score: float
    recency_score: float
    population_score: float
    final_score: float

    def to_context_str(self) -> str:
        """Formatted string for LLM context window."""
        return (
            f"[SOURCE: {self.title} ({self.source}, {self.publication_year}) "
            f"| Evidence: {self.evidence_level}]\n{self.text}"
        )


class PopulationAwareRetriever:
    """
    Equity-aware retriever that re-ranks ChromaDB results using:
      - Recency: publications from current year - 5 onwards get a boost
      - Population match: chunks tagged for the patient's race/ethnicity
        or specific risk factors (stimulants, preterm) get a boost
      - Disorder relevance: chunks tagged for the flagged disorder

    Usage:
        retriever = PopulationAwareRetriever()
        chunks = retriever.retrieve(
            patient_context=ctx,
            disorder_focus="celiac_disease"
        )
    """

    CURRENT_YEAR = date.today().year
    RECENCY_CUTOFF_YEARS = 5        # papers within 5 years get recency boost
    POPULATION_BOOST = 0.25         # added to final score for population match
    RECENCY_BOOST    = 0.20         # added to final score for recent papers
    GUIDELINE_BOOST  = 0.10         # added for guideline-level evidence

    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )
        self._vectorstore: Chroma | None = None

    def _load_vectorstore(self) -> Chroma:
        if self._vectorstore is None:
            if not Path(CHROMA_PERSIST_DIR).exists():
                raise RuntimeError(
                    "Vector store not found. Run: python -m growth_radar.rag.indexer"
                )
            self._vectorstore = Chroma(
                collection_name=CHROMA_COLLECTION,
                embedding_function=self.embeddings,
                persist_directory=CHROMA_PERSIST_DIR,
            )
        return self._vectorstore

    def _build_query(
        self,
        patient_tags: list[str],
        disorder_focus: str,
        additional_context: str = "",
    ) -> str:
        """
        Construct a rich query string that captures both the clinical question
        and the patient's demographic context.

        Example output:
            "growth failure celiac disease screening short stature
             Asian-American female pediatric stimulant medication"
        """
        disorder_query_map = {
            "celiac_disease":          "celiac disease growth failure short stature tTG-IgA screening",
            "turner_syndrome":         "Turner syndrome karyotype short stature girl pubertal delay",
            "growth_hormone_deficiency": "growth hormone deficiency IGF-1 velocity stimulation test",
            "hypothyroidism":          "hypothyroidism TSH thyroid growth deceleration Hashimoto",
        }
        base_query = disorder_query_map.get(
            disorder_focus,
            f"{disorder_focus} pediatric growth diagnosis"
        )
        # Append population tags to bias retrieval toward relevant populations
        population_str = " ".join(patient_tags)
        full_query = f"{base_query} {population_str} {additional_context}".strip()
        return full_query

    def _score_chunk(
        self,
        doc: Document,
        sim_score: float,
        patient_tags: list[str],
        disorder_focus: str,
    ) -> RetrievedChunk:
        """
        Compute final score = similarity + recency_boost + population_boost.
        """
        meta = doc.metadata
        pub_year    = int(meta.get("publication_year", 2000))
        evidence_level = meta.get("evidence_level", "review")

        # Parse JSON-serialized lists back from ChromaDB metadata
        try:
            pop_tags = json.loads(meta.get("population_tags", "[]"))
        except (json.JSONDecodeError, TypeError):
            pop_tags = []
        try:
            dis_tags = json.loads(meta.get("disorder_tags", "[]"))
        except (json.JSONDecodeError, TypeError):
            dis_tags = []

        # Recency score
        years_old = max(0, self.CURRENT_YEAR - pub_year)
        recency_score = (
            self.RECENCY_BOOST if years_old <= self.RECENCY_CUTOFF_YEARS else 0.0
        )

        # Population match score
        # "all" tag matches everyone; specific tags match patient's population
        population_tags_lower = [t.lower() for t in pop_tags]
        patient_tags_lower    = [t.lower() for t in patient_tags]
        population_score = 0.0
        if "all" in population_tags_lower:
            population_score += self.POPULATION_BOOST * 0.5   # partial boost for generic evidence
        for tag in patient_tags_lower:
            if tag in population_tags_lower:
                population_score += self.POPULATION_BOOST      # full boost for exact match
        population_score = min(population_score, self.POPULATION_BOOST * 1.5)  # cap

        # Evidence level boost
        guideline_bonus = self.GUIDELINE_BOOST if evidence_level in ("guideline", "RCT") else 0.0

        # Disorder relevance (small penalty if no disorder tag match)
        disorder_penalty = 0.0 if disorder_focus in dis_tags else -0.05

        final_score = sim_score + recency_score + population_score + guideline_bonus + disorder_penalty

        return RetrievedChunk(
            text=doc.page_content,
            source=meta.get("source", "unknown"),
            title=meta.get("title", "unknown"),
            publication_year=pub_year,
            evidence_level=evidence_level,
            disorder_tags=dis_tags,
            population_tags=pop_tags,
            similarity_score=sim_score,
            recency_score=recency_score,
            population_score=population_score,
            final_score=final_score,
        )

    def retrieve(
        self,
        patient_tags: list[str],
        disorder_focus: str,
        top_k: int = TOP_K_CHUNKS,
        additional_context: str = "",
    ) -> list[RetrievedChunk]:
        """
        Main retrieval method. Returns top_k chunks ranked by final_score.

        Args:
            patient_tags:       From PatientContext.population_tags
                                e.g. ["Asian-American", "female", "stimulant_growth_suppression"]
            disorder_focus:     One of TARGET_DISORDERS
            top_k:              Number of chunks to return
            additional_context: Optional free-text to enrich the query
        """
        vectorstore = self._load_vectorstore()
        query = self._build_query(patient_tags, disorder_focus, additional_context)

        # Retrieve more than top_k initially so we can re-rank
        n_initial = min(top_k * 4, 40)
        raw_results: list[tuple[Document, float]] = (
            vectorstore.similarity_search_with_relevance_scores(query, k=n_initial)
        )

        # Score and re-rank
        scored: list[RetrievedChunk] = []
        for doc, sim_score in raw_results:
            chunk = self._score_chunk(doc, sim_score, patient_tags, disorder_focus)
            scored.append(chunk)

        scored.sort(key=lambda c: c.final_score, reverse=True)
        return scored[:top_k]

    def retrieve_for_all_disorders(
        self,
        patient_tags: list[str],
        disorders: list[str],
        top_k_per_disorder: int = 3,
    ) -> dict[str, list[RetrievedChunk]]:
        """
        Retrieve evidence for multiple disorders at once.
        Returns a dict: disorder_name → list of chunks
        """
        return {
            disorder: self.retrieve(patient_tags, disorder, top_k=top_k_per_disorder)
            for disorder in disorders
        }

    def format_for_llm(self, chunks: list[RetrievedChunk]) -> str:
        """
        Format retrieved chunks into a context block for the LLM prompt.
        De-duplicates by title to avoid repeating the same source.
        """
        seen_titles: set[str] = set()
        formatted: list[str] = []
        for i, chunk in enumerate(chunks, 1):
            key = f"{chunk.title}_{chunk.publication_year}"
            if key in seen_titles:
                continue
            seen_titles.add(key)
            formatted.append(f"[Evidence {i}] {chunk.to_context_str()}")
        return "\n\n".join(formatted)
