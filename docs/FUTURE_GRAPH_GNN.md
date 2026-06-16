# Future work: graph representations & GNN embeddings

**Status: deferred (not implemented).** This file is a marker of *where* the current
framework would need to change to support molecular **graphs** + **Graph Neural Network
(GNN)** embeddings, so the idea isn't lost. See `docs/ROADMAP.md` for sequencing.

## Decision summary

- **Use RDKit, not OpenBabel, for graph construction.** RDKit is already a hard
  dependency and is what the PyG/DGL ecosystem expects. (OpenBabel is installed in the
  env and fine for format conversion, but adds nothing on the ML path.)
- **GNNs are a strong fit for *embeddings / retrieval* (Task 2 RAG) and *property
  prediction* (Task 4)** — a learned alternative to fixed fingerprints.
- **Graph *generation* is a much larger undertaking** (JT-VAE / GraphAF / GFlowNets /
  graph diffusion) than the existing autoregressive SMILES path. Keep sequence models for
  generation; add GNNs only on the encoder/embedding side first.

## Integration points (where code changes are needed)

| # | Location | Change |
|---|----------|--------|
| 1 | `chemiker/representations/graphs.py` *(new)* | RDKit `Mol → torch_geometric.data.Data`: atom features (element one-hot, degree, formal charge, hybridization, aromaticity, H-count, chirality) as nodes; bond features (type, conjugation, ring, stereo) as edges. Sibling to `fingerprints.py`. |
| 2 | `chemiker/embeddings/` *(Task 2 module)* | Add `GNNEmbedder(BaseEmbedder)` — **the cleanest insertion point**. The `BaseEmbedder` abstraction makes a GNN a drop-in replacement for `FingerprintEmbedder` in RAG retrieval. Register as `@EmbedderRegistry.register('gnn')`. See the `# GNN-INTEGRATION POINT` marker in `chemiker/embeddings/base.py`. |
| 3 | `chemiker/models/base.py` | `BaseGenerator` is sequence-shaped (`input_ids`/`attention_mask`/`labels`, `GenerationOutput.sequences`). A GNN **encoder** is not a generator — add a parallel `BaseEncoder` + `EncoderRegistry`. A GNN **graph-generator** would need its own `BaseGraphGenerator`. |
| 4 | `chemiker/data/dataset.py` | `MolecularDataset` emits token tensors. The graph path needs a `GraphDataset` and a PyG collate (`torch_geometric.data.Batch.from_data_list`) instead of padded-tensor batching. |
| 5 | `chemiker/config.py` (`ModelConfig`) | Add GNN fields: `node_feat_dim`, `edge_feat_dim`, `message_passing_steps`, `readout` (`mean`/`sum`/`attention`), `gnn_type` (`gin`/`dmpnn`/`gat`). |
| 6 | `pyproject.toml` | New optional extra `graphs = ["torch-geometric>=2.5"]` (heavier, compiled deps — keep optional, mirror the existing `selfies`/`databases` extras). Add to `all`. |
| 7 | `chemiker/tokenizers/` | Bypassed entirely on the graph path (graphs skip tokenization). No change, noted for clarity. |

## Suggested first encoder

`GIN` (Graph Isomorphism Network) as the simplest strong baseline, or a `D-MPNN`
(Chemprop-style, edge-centric) for closer-to-SOTA property/retrieval embeddings.
