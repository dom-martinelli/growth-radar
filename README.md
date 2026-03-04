# GrowthRadar — Prototype Architecture

```
growth_radar/
├── fhir/
│   └── client.py          # SMART on FHIR patient data fetcher
├── rag/
│   ├── corpus/            # Evidence documents (PDFs, text)
│   ├── indexer.py         # LangChain document loading + embedding
│   └── retriever.py       # Population-aware retrieval
├── pipeline/
│   ├── signatures.py      # DSPy typed I/O signatures
│   ├── modules.py         # DSPy modules (the LLM reasoning steps)
│   └── program.py         # Assembled DSPy program
├── eval/
│   ├── vignettes.py       # Synthetic patient test cases
│   └── test_pipeline.py   # DeepEval test suite
├── config.py              # API keys, model settings
└── main.py                # Run the full pipeline on a patient
```
