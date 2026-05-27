# Chapter 4: Graph Attention Networks

## Core Idea

Graph attention networks learn how much each neighbor should influence a node update. The chapter applies GAT and GATv2 to review spam/fraud detection and compares them with non-GNN baselines.

## Frameworks Introduced

- **GAT model**
  - When to use: neighbors differ in importance and uniform aggregation is too crude.
  - How: use attention coefficients over neighborhoods, often with multi-head attention.
- **GATv2 refinement**
  - When to use: standard GAT's static attention ranking is too restrictive.
  - How: use dynamic attention scoring via `GATv2Conv`.
- **Baseline ladder**
  - When to use: deciding whether a GNN is worth using.
  - How: train non-GNN baselines, then GCN, then GAT/GATv2; compare metrics and operational complexity.
- **Imbalance handling**
  - When to use: fraud/spam classes are rare.
  - How: evaluate precision, recall, F1, confusion matrices, and sampling/class weighting rather than accuracy alone.

## Key Concepts

- **Attention coefficient**: learned weight for a neighbor's contribution.
- **Multi-head attention**: multiple attention mechanisms whose outputs are concatenated or averaged.
- **GATConv**: PyG layer implementing graph attention.
- **GATv2Conv**: PyG variant with a more expressive attention mechanism.
- **NeighborLoader**: PyG mini-batch loader that samples neighborhoods.
- **Over-smoothing**: node representations become too similar after repeated propagation.
- **Class imbalance**: minority target classes are underrepresented and easy to miss.

## Mental Models

- Use attention when the graph asks "which neighbor matters?" rather than "what is the average neighborhood?"
- Treat fraud detection as a precision/recall problem, not just an accuracy problem.
- Compare GAT against XGBoost/MLP baselines because tabular features may already carry most signal.
- Attention adds computation; deploy it only when it adds measurable value or useful diagnostics.

## Anti-patterns

- **Accuracy-only fraud evaluation**: high accuracy can mean the model ignores fraud.
- **Assuming attention explains truth**: attention weights expose model behavior, not guaranteed causal mechanisms.
- **Full-batch attention on large graphs**: memory cost grows quickly; use neighborhood sampling.

## Code Examples

```python
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import GATConv

loader = NeighborLoader(
    data,
    num_neighbors=[15, 10],
    batch_size=1024,
    input_nodes=data.train_mask,
)

class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=4):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads)
        self.conv2 = GATConv(hidden_channels * heads, out_channels, heads=1)
```

- **What it demonstrates**: combining sampled mini-batches with attention layers.

## Reference Tables

| Model | Use when | Strength | Cost |
|---|---|---|---|
| XGBoost/MLP | features dominate topology | strong tabular baseline | ignores graph propagation |
| GCN | neighbor averages are enough | simple GNN baseline | uniform neighbor weighting |
| GAT | neighbor importance varies | learned weighting | higher memory/compute |
| GATv2 | dynamic attention ranking matters | more expressive attention | extra tuning |

## Key Takeaways

1. GAT learns neighbor weights instead of relying on fixed aggregation.
2. Fraud and spam tasks need minority-class metrics.
3. GAT should be compared against strong non-GNN and GCN baselines.
4. Neighbor sampling is often required for practical GAT training.
5. Over-smoothing remains a risk even with attention.

## Connects To

- **Ch 3**: extends convolutional aggregation with attention.
- **Ch 6**: adapts attention to dynamic graph settings.
- **Ch 7**: scaling attention requires sampling and hardware planning.
