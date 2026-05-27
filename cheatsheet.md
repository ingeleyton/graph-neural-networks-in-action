# Cheatsheet

## Model Choice

| Situation | Start with | Escalate to |
|---|---|---|
| Need structural baseline | Node2Vec + classifier | GNN embeddings |
| Homogeneous node classification | GCN | GraphSAGE or GAT |
| New nodes appear after training | GraphSAGE | sampled inductive GNN |
| Neighbor importance varies | GAT | GATv2 |
| Predict missing/future edges | GAE | VGAE |
| Relations evolve over time | spatiotemporal GNN | NRI-style model |
| Graph is too large full-batch | NeighborLoader | distributed/remote/coarsened training |

## GNN Fit Check

| Ask | Good sign | Warning sign |
|---|---|---|
| Do edges encode useful signal? | neighbors share target-relevant patterns | edges are arbitrary joins |
| Is tabular baseline weak? | graph features improve validation | tabular model already solves it |
| Are labels leakage-safe? | splits respect time/edges | target-derived edges/features leak |
| Will new nodes appear? | inductive architecture planned | transductive embeddings only |

## Common PyG Objects

| Object/API | Use |
|---|---|
| `Data` | homogeneous graph |
| `HeteroData` | multiple node/edge types |
| `edge_index` | sparse edge list tensor |
| `GCNConv` | GCN layer |
| `SAGEConv` | GraphSAGE layer |
| `GATConv`, `GATv2Conv` | graph attention layers |
| `VGAE` | variational graph autoencoder |
| `NeighborLoader` | neighborhood mini-batching |
| `RandomLinkSplit` | link prediction splits |
| `negative_sampling` | non-edge examples |

## Scaling Levers

| Bottleneck | Try first |
|---|---|
| GPU OOM | lower fanout/batch size, sparse representation |
| Slow data loading | profile loader, prefetch/cache, improve storage locality |
| Full graph too large | neighbor sampling |
| Training too slow across one GPU | DDP after loader is healthy |
| Feature store too large | remote storage/backend |
| Graph too noisy or huge | coarsening |

## Evaluation Reminders

- Compare against non-GNN baselines.
- Report task-appropriate metrics: class-level F1 for imbalance, AUC/AP for link prediction, temporal holdout for dynamic graphs.
- Validate graph construction and splits before tuning.
- Treat attention and embeddings as model signals, not causal explanations.
