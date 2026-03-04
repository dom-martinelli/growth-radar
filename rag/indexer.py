"""
rag/indexer.py — Evidence corpus ingestion pipeline.

What this does:
  - Loads evidence documents (PDFs, text files) from rag/corpus/
  - Chunks them into ~500-token passages
  - Attaches metadata: publication_year, population_tags, disorder_tags, evidence_level
  - Embeds using sentence-transformers (local, no API cost)
  - Persists to ChromaDB vector store

Run once to build the index:
    python -m growth_radar.rag.indexer

The metadata attached to each chunk is what enables the equity-aware
retrieval — when querying for a Black female patient, we can boost
chunks tagged ["Black/African American", "female"] over generic chunks.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader,
)
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import CHROMA_PERSIST_DIR, CHROMA_COLLECTION, EMBEDDING_MODEL

# ── Document metadata schema ──────────────────────────────────────────────────
#
# Each document in rag/corpus/ has a companion .meta.json with this shape:
#
#   {
#     "title":           "ESPGHAN 2020 Celiac Disease Guidelines",
#     "source":          "ESPGHAN",
#     "publication_year": 2020,
#     "evidence_level":  "guideline",      # guideline | RCT | cohort | review | case_series
#     "disorder_tags":   ["celiac_disease"],
#     "population_tags": ["pediatric", "all"],
#     "notes":           "European guidelines, biopsy criteria, no-biopsy pathway"
#   }
#
# If no .meta.json exists, defaults are assigned.

CORPUS_DIR = Path(__file__).parent / "corpus"

DEFAULT_META = {
    "source":          "unknown",
    "publication_year": 2000,
    "evidence_level":  "review",
    "disorder_tags":   [],
    "population_tags": ["pediatric", "all"],
}

# ── Built-in seed documents ───────────────────────────────────────────────────
#
# These are text summaries of key guidelines/papers embedded directly in code
# so the prototype works immediately without any PDFs.
# Add real PDFs to rag/corpus/ for higher fidelity.

SEED_DOCUMENTS: list[tuple[str, dict]] = [
    # ── Celiac disease ────────────────────────────────────────────────────────
    (
        """
ESPGHAN 2020 Pediatric Celiac Disease Guidelines (Key Points)

Diagnosis and Growth:
- Celiac disease (CD) affects approximately 1% of the general population.
- Short stature and growth failure are among the most common non-classical presentations in children.
- Clinicians should consider celiac serology (tTG-IgA + total IgA) BEFORE growth hormone stimulation testing in children with unexplained short stature.
- Up to 25% of children with CD present with growth failure as their SOLE symptom, without any gastrointestinal complaints.
- ESPGHAN recommends: short stature alone is sufficient indication for CD screening.

No-biopsy pathway:
- Children with tTG-IgA >10x ULN and positive EMA can be diagnosed without biopsy if HLA-DQ2/DQ8 is positive.
- Annual growth monitoring is essential for children with known CD risk factors.

Population notes:
- Most guideline data derived from European (predominantly white) populations.
- Clinicians should maintain high suspicion in any pediatric patient with unexplained growth failure regardless of ethnicity.
        """,
        {
            "title": "ESPGHAN 2020 Pediatric Celiac Disease Guidelines",
            "source": "ESPGHAN",
            "publication_year": 2020,
            "evidence_level": "guideline",
            "disorder_tags": ["celiac_disease"],
            "population_tags": ["pediatric", "all"],
        }
    ),
    (
        """
Systematic Growth Monitoring for Early Detection of Celiac Disease (Saari et al., JAMA Pediatrics 2015)

Study: Finnish cohort of 51,332 healthy children vs. 177 with biopsy-confirmed celiac disease.
Key findings:
- Computerized growth screening parameters achieved AUC of 0.88 (girls) and 0.84 (boys) for celiac detection.
- Growth abnormalities were detectable 24 months BEFORE clinical diagnosis on average.
- Children with growth-only presentation (no GI symptoms) had lower tTG-IgA titers, making serological detection harder.
- Short stature as sole feature: 25% of diagnosed children. These were systematically older, suggesting longer diagnostic delay.

Implications for clinical practice:
- Growth velocity monitoring is the most sensitive early marker for celiac disease in children without classic symptoms.
- Annual height velocity below 5th percentile for age should trigger celiac serology.
        """,
        {
            "title": "Systematic growth monitoring for early detection of celiac disease",
            "source": "JAMA Pediatrics",
            "publication_year": 2015,
            "evidence_level": "cohort",
            "disorder_tags": ["celiac_disease"],
            "population_tags": ["pediatric", "all", "Finnish"],
        }
    ),

    # ── Turner syndrome ───────────────────────────────────────────────────────
    (
        """
2023 Aarhus International Turner Syndrome Consensus Update

Diagnosis and timing:
- Turner syndrome (TS) occurs in approximately 1 in 2,500 live female births.
- Median age at diagnosis historically 15.1 years (Danish registry); 20% diagnosed in adulthood.
- Short stature is the MOST CONSISTENT presenting feature. Classic features (webbed neck, lymphedema) are absent in >50% of cases, especially mosaic TS (45,X/46,XX).
- ANY girl with unexplained short stature >2 SD below mean should receive karyotyping.
- Girls with unexplained short stature >1.5 SD below midparental height target should also be karyotyped.

Why diagnosis is delayed:
- Classic phenotype not required for diagnosis; many girls have normal appearance.
- Short stature attributed to familial genetics without formal evaluation.
- Mosaic karyotypes (50% of cases) have milder phenotypes.

Treatment windows:
- Growth hormone can be started as early as age 2; each year of delay reduces final height gain.
- GH treatment adds approximately 10 cm to adult height compared to untreated controls.
- Estrogen replacement should begin ~12-13 years to mimic normal puberty and protect bone density.
- Fertility preservation (oocyte cryopreservation) must be discussed before estrogen initiation.

Cardiac surveillance:
- Bicuspid aortic valve: ~30% of TS patients. Missed diagnosis risks aortic dissection.
- Coarctation of aorta: ~10%. Cardiac MRI at diagnosis and every 5-10 years.
- Standardized mortality ratio: 2.86, driven primarily by cardiovascular disease.
        """,
        {
            "title": "2023 Aarhus International Turner Syndrome Consensus",
            "source": "Aarhus Consensus",
            "publication_year": 2023,
            "evidence_level": "guideline",
            "disorder_tags": ["turner_syndrome"],
            "population_tags": ["pediatric", "female", "all"],
        }
    ),
    (
        """
EHR Algorithm for Turner Syndrome Detection (Alexandrou et al., Cincinnati Children's)

Method: Programmed EHR alert to flag girls with:
  - Height SDS < -2.0
  - Height SDS at least 1.0 below midparental height SDS
  - BMI above 5th percentile
  - No chronic disease on problem list
  - No karyotype documented

Results:
- 6% of flagged girls received new Turner syndrome diagnosis.
- Additional 2 girls identified with other chromosomal abnormalities.
- Algorithm also flagged girls receiving GH for "idiopathic short stature" who lacked karyotype.
- Authors conclude: EHR-based alerts are effective at prompting karyotyping that was known to be indicated but overlooked.

Relevance to health equity:
- Algorithm was agnostic to race/ethnicity, meaning it catches missed cases across all demographic groups equally.
- Short stature cutoffs should be adjusted for population-specific reference data to avoid false negatives in populations with shorter average stature.
        """,
        {
            "title": "EHR Algorithm for Turner Syndrome Detection",
            "source": "Cincinnati Children's / J Pediatrics",
            "publication_year": 2022,
            "evidence_level": "cohort",
            "disorder_tags": ["turner_syndrome"],
            "population_tags": ["pediatric", "female", "all"],
        }
    ),

    # ── Growth hormone deficiency ─────────────────────────────────────────────
    (
        """
Pediatric Endocrine Society GHD Guidelines and NordiNet International Outcome Study

Diagnosis:
- GHD prevalence: ~1:4,000 children. Pediatric GH treatment initiated mean age 9.5 years in USA vs. 4.9 years in Germany.
- Constitutional delay of growth and puberty (CDGP) mimics GHD. Key differentiator: bone age (delayed in both), but IGF-1 and IGF-BP3 are low-normal in CDGP and low in GHD.
- GH stimulation testing should be preceded by: karyotype (if female), celiac serology, thyroid function tests — to rule out treatable causes first.
- Red flags warranting urgent referral: growth velocity <-2 SD for age, height SDS decreasing >0.5 SD over 1 year, or height SDS >2.5 below midparental target.

Treatment windows (NordiNet data, n=2,890):
- Early treatment (started <8 years): near-adult height SDS = -0.76
- Late treatment (started >12 years): near-adult height SDS = -1.21
- Each year of treatment delay costs approximately 0.25–0.5 cm final height.
- Metabolic benefits (body composition, lipid profile) also favor early treatment.

Population-specific notes:
- Children on stimulant medications (methylphenidate, amphetamine) show 1–2 cm/yr height suppression.
  Height velocity should be interpreted with awareness of stimulant exposure.
- Growth charts designed for specific conditions (Down syndrome, Turner syndrome) should replace CDC 2000 charts when applicable.
        """,
        {
            "title": "PES GHD Guidelines and NordiNet Outcome Study",
            "source": "Pediatric Endocrine Society / NordiNet",
            "publication_year": 2023,
            "evidence_level": "guideline",
            "disorder_tags": ["growth_hormone_deficiency"],
            "population_tags": ["pediatric", "all"],
        }
    ),

    # ── Hypothyroidism ────────────────────────────────────────────────────────
    (
        """
Acquired Hypothyroidism in Children: Growth Impact and Diagnostic Delay

Epidemiology:
- Hashimoto's thyroiditis: ~1:1,250 children; peak onset ages 9–11.
- Subclinical hypothyroidism may persist years before clinical symptoms emerge.
- Growth deceleration often precedes classic symptoms (fatigue, weight gain, constipation) by 1–3 years.
- 80% of children with acquired hypothyroidism are asymptomatic at diagnosis.

Why diagnosis is delayed:
- Weight gain attributed to lifestyle, diet.
- Fatigue attributed to adolescent sleep habits or anxiety.
- Growth deceleration not recognized because no systematic velocity tracking.
- Diagnostic overshadowing: symptoms attributed to concurrent conditions (ADHD, intellectual disability).

Growth consequences of delayed treatment:
- Mean height SDS at diagnosis in growth-referral cohorts: -2.7 SDS (lost 2.5 SDS from premorbid trajectory).
- Pubertal children (Tanner 2+) at diagnosis reach significantly shorter final height than prepubertal children.
  Final height SDS: -2.82 (pubertal) vs. -1.52 (prepubertal) after treatment.
- Bone age advance after T4 initiation narrows remaining growth window.
- Catch-up weight: complete within 6 months. Catch-up height: 2–4 years, often incomplete.

Screening recommendation:
- Thyroid function (TSH, free T4) should be obtained in any child with unexplained growth deceleration.
- No minimum symptom burden required — growth failure alone is sufficient indication.
        """,
        {
            "title": "Acquired Hypothyroidism in Children: Growth and Diagnostic Delay",
            "source": "MDPI Children / Pediatric Endocrinology Reviews",
            "publication_year": 2024,
            "evidence_level": "review",
            "disorder_tags": ["hypothyroidism"],
            "population_tags": ["pediatric", "all"],
        }
    ),

    # ── Health equity ─────────────────────────────────────────────────────────
    (
        """
Growth Reference Data and Health Equity in Pediatric Populations

CDC 2000 Growth Charts — known limitations:
- Calibrated primarily on non-Hispanic white children from NHANES surveys.
- May misclassify healthy Asian-American children as short stature (false positives) or
  miss growth failure in populations with taller average stature.
- WHO 2006/2007 Multicentre Growth Reference Study: used optimal conditions across 6 countries
  (Brazil, Ghana, India, Norway, Oman, USA). Better international representation.

Asian-American specific:
- Multiple studies show mean adult height for Asian-American children 2–4 cm shorter than
  CDC 2000 median. Using CDC charts may over-identify short stature in this group.
- Recommended: WHO 2007 charts as first line; supplement with Korean KCDC (2017) or
  Chinese 2015 standards when available.

Stimulant medication effects on growth:
- Methylphenidate: suppresses growth 1.0–2.2 cm/year in first 1–2 years of treatment.
  Effect attenuates over time; most children show catch-up growth if discontinued.
- Height velocity should be corrected for stimulant exposure; otherwise GHD may be
  over-suspected in ADHD children on stimulants.
- ADHD disproportionately diagnosed in boys and in certain racial/ethnic groups, making
  stimulant-corrected velocity assessment an equity issue.

Black/African American patients:
- Celiac disease historically under-diagnosed in Black patients due to assumption it is
  a "white European disease." Recent studies show comparable seroprevalence.
- Pain assessment bias (racial) is well-documented; clinicians should be vigilant against
  minimizing somatic complaints in Black children with growth concerns.
- Turner syndrome: phenotypic features may differ; lymphedema may be less prominent.
        """,
        {
            "title": "Growth Reference Data and Health Equity in Pediatric Populations",
            "source": "Review / Expert Consensus",
            "publication_year": 2023,
            "evidence_level": "review",
            "disorder_tags": ["growth_hormone_deficiency", "celiac_disease", "turner_syndrome"],
            "population_tags": [
                "pediatric", "Asian-American", "Black/African American",
                "stimulant_growth_suppression", "all"
            ],
        }
    ),
]


# ── Indexer ───────────────────────────────────────────────────────────────────

class EvidenceIndexer:
    """
    Builds and maintains the ChromaDB evidence store.

    Usage:
        indexer = EvidenceIndexer()
        indexer.build()           # build from scratch
        indexer.add_pdf("path/to/paper.pdf", meta_dict)
    """

    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=80,
            separators=["\n\n", "\n", ". ", " "],
        )

    def _make_documents(self, text: str, meta: dict) -> list[Document]:
        """Split text into chunks and attach metadata to each chunk."""
        chunks = self.splitter.split_text(text)
        docs = []
        for i, chunk in enumerate(chunks):
            docs.append(Document(
                page_content=chunk,
                metadata={
                    **meta,
                    "chunk_index": i,
                    # Serialize lists to strings for ChromaDB compatibility
                    "disorder_tags":   json.dumps(meta.get("disorder_tags", [])),
                    "population_tags": json.dumps(meta.get("population_tags", [])),
                },
            ))
        return docs

    def build(self, force_rebuild: bool = False) -> Chroma:
        """
        Build (or load) the vector store.
        Pass force_rebuild=True to re-index from scratch.
        """
        if not force_rebuild and os.path.exists(CHROMA_PERSIST_DIR):
            print(f"[Indexer] Loading existing vector store from {CHROMA_PERSIST_DIR}")
            return Chroma(
                collection_name=CHROMA_COLLECTION,
                embedding_function=self.embeddings,
                persist_directory=CHROMA_PERSIST_DIR,
            )

        print("[Indexer] Building vector store from seed documents...")
        all_docs: list[Document] = []

        # 1. Seed documents (inline text — always included)
        for text, meta in SEED_DOCUMENTS:
            all_docs.extend(self._make_documents(text.strip(), meta))

        # 2. Any PDFs or text files in rag/corpus/
        if CORPUS_DIR.exists():
            for path in CORPUS_DIR.iterdir():
                if path.suffix.lower() == ".pdf":
                    meta = self._load_meta(path)
                    loader = PyPDFLoader(str(path))
                    raw_docs = loader.load()
                    full_text = "\n\n".join(d.page_content for d in raw_docs)
                    all_docs.extend(self._make_documents(full_text, meta))
                    print(f"  + Indexed PDF: {path.name}")
                elif path.suffix.lower() == ".txt":
                    meta = self._load_meta(path)
                    loader = TextLoader(str(path))
                    raw_docs = loader.load()
                    full_text = "\n\n".join(d.page_content for d in raw_docs)
                    all_docs.extend(self._make_documents(full_text, meta))
                    print(f"  + Indexed text: {path.name}")

        print(f"[Indexer] Total chunks: {len(all_docs)}")

        os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
        vectorstore = Chroma.from_documents(
            documents=all_docs,
            embedding=self.embeddings,
            collection_name=CHROMA_COLLECTION,
            persist_directory=CHROMA_PERSIST_DIR,
        )
        vectorstore.persist()
        print(f"[Indexer] Saved to {CHROMA_PERSIST_DIR}")
        return vectorstore

    def _load_meta(self, doc_path: Path) -> dict:
        """Load companion .meta.json if it exists, else return defaults."""
        meta_path = doc_path.with_suffix(".meta.json")
        if meta_path.exists():
            with open(meta_path) as f:
                return {**DEFAULT_META, **json.load(f)}
        return {**DEFAULT_META, "title": doc_path.stem}

    def add_pdf(self, pdf_path: str, meta: dict) -> None:
        """
        Add a single PDF to an existing vector store.
        Call this to incrementally add new papers without rebuilding.
        """
        vectorstore = self.build()  # loads existing
        loader = PyPDFLoader(pdf_path)
        raw_docs = loader.load()
        full_text = "\n\n".join(d.page_content for d in raw_docs)
        docs = self._make_documents(full_text, {**DEFAULT_META, **meta})
        vectorstore.add_documents(docs)
        vectorstore.persist()
        print(f"[Indexer] Added {len(docs)} chunks from {pdf_path}")


if __name__ == "__main__":
    # Build the index when run directly
    indexer = EvidenceIndexer()
    indexer.build(force_rebuild=True)
    print("Index built successfully.")
