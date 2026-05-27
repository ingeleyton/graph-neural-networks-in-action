# Patterns

## Graph-First Problem Framing

**When to use**: Starting any GNN project.

**How**: Define prediction target, node semantics, edge semantics, features, labels, time boundary, graph type, and evaluation split before choosing the architecture.

**Trade-offs**: Slower start, but prevents invalid modeling assumptions and leakage.

## Baseline Ladder

**When to use**: Deciding whether a GNN is justified.

**How**: Compare tabular baseline -> structural embedding baseline -> simple GNN -> specialized GNN. Keep splits and metrics consistent.

**Trade-offs**: Requires extra experiments, but clarifies whether graph learning adds value.

## Node2Vec Structural Baseline

**When to use**: Need fast graph-aware features or visualization.

**How**: Generate biased random walks, train embeddings, evaluate with downstream classifier or visualization.

**Trade-offs**: Fast and interpretable as structure baseline; transductive and weaker when node features matter.

## GCN First Baseline

**When to use**: Homogeneous graph node classification.

**How**: Build a two-layer `GCNConv` model, train with masks, evaluate class-level metrics.

**Trade-offs**: Simple and strong baseline; can over-smooth and may not scale full-batch.

## GraphSAGE for Inductive Aggregation

**When to use**: Need unseen-node generalization or configurable aggregation.

**How**: Use `SAGEConv`, choose `aggr`, tune depth/fanout, and validate with sampled batches if needed.

**Trade-offs**: More flexible than GCN; aggregation and sampling choices add tuning surface.

## Attention for Uneven Neighbor Importance

**When to use**: Some neighbors should matter more than others, such as fraud or review graphs.

**How**: Use `GATConv` or `GATv2Conv`, set heads, compare against GCN and non-GNN baselines, monitor minority metrics.

**Trade-offs**: Better adaptive weighting; higher memory and compute cost.

## Link Prediction with GAE/VGAE

**When to use**: Predicting missing or future edges.

**How**: Split edges, encode nodes with a GNN, decode edge scores, train on positives plus negative samples.

**Trade-offs**: Natural for recommendation and reconstruction; leakage control is critical.

## Dynamic Graph Encoder-Decoder

**When to use**: Relations and states change over time.

**How**: Encode spatial relations per snapshot, add temporal memory with GRU/RNN, and split data by time.

**Trade-offs**: Captures time-dependent relations; harder to validate and scale.

## NRI for Latent Relations

**When to use**: Interactions are not directly observed but can be inferred from trajectories.

**How**: Encode trajectories into relation distributions, use Gumbel-Softmax relaxation, decode future states.

**Trade-offs**: Powerful for motion/physical systems; inferred relations need external validation.

## Scaling Diagnosis Before Intervention

**When to use**: Training/inference is too slow or too large.

**How**: Measure memory, sampler latency, GPU utilization, IO, fanout expansion, and batch time. Pick the smallest lever that addresses the bottleneck.

**Trade-offs**: Requires instrumentation, but avoids expensive or irrelevant changes.

## Neighbor Sampling

**When to use**: Full-batch training is infeasible.

**How**: Use `NeighborLoader` with layer-wise fanouts and batch size tuned to memory.

**Trade-offs**: Controls memory; introduces sampling variance and may miss important context.

## Graph ETL to PyG

**When to use**: Moving from raw data to model-ready tensors.

**How**: Extract source tables, construct node/edge IDs, build features, validate schema, convert to `Data` or `HeteroData`, persist splits.

**Trade-offs**: Engineering-heavy, but reproducibility and correctness depend on it.
