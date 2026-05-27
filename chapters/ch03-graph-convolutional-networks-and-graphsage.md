# Chapter 3: Graph Convolutional Networks and GraphSAGE

## Core Idea

GCN and GraphSAGE are practical baseline architectures for node prediction. The chapter uses product co-purchase data to show how neighborhood aggregation, dropout, depth, and PyG layers affect performance.

## Frameworks Introduced

- **GCN baseline**
  - When to use: first convolutional baseline for homogeneous graph node classification.
  - How: stack `GCNConv` layers, train with masks/splits, evaluate class performance.
- **GraphSAGE baseline**
  - When to use: inductive node representation or configurable neighborhood aggregation.
  - How: use `SAGEConv`, pick an aggregation method, and tune hidden dimensions/depth.
- **Aggregation design**
  - When to use: model behavior depends on how neighbor messages are summarized.
  - How: compare mean, max, pool, and more expressive aggregation against validation metrics.
- **Optimization refinements**
  - When to use: baseline underfits, overfits, or smooths representations.
  - How: tune dropout, model depth, hidden channels, Jumping Knowledge, and aggregation.

## Key Concepts

- **GCNConv**: PyG graph convolution layer based on normalized neighbor aggregation.
- **SAGEConv**: PyG GraphSAGE layer supporting aggregation choices.
- **Neighborhood aggregation**: function that summarizes neighbor representations.
- **Dropout**: regularization by randomly masking activations during training.
- **Model depth**: number of message-passing layers and therefore hop reach.
- **Jumping Knowledge**: combines intermediate layer outputs to reduce depth issues.
- **ogbn-products**: Amazon co-purchase graph used for node/product category prediction.

## Mental Models

- Start with GCN for a clean baseline, then move to GraphSAGE when aggregation and inductive behavior matter.
- Each additional layer increases hop reach and risk of noisy or over-smoothed representations.
- Aggregation is a modeling assumption: it states which neighborhood statistic is useful.
- Product bundle examples connect node classification outputs to business-facing recommendations.

## Anti-patterns

- **Tuning architecture before data splits**: invalid masks make model comparisons meaningless.
- **Assuming deeper is better**: deeper GNNs can wash away class-specific signals.
- **Ignoring class-level performance**: aggregate accuracy can hide weak categories.

## Code Examples

```python
from torch_geometric.nn import GCNConv, SAGEConv

class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=0.5, training=self.training)
        return self.conv2(x, edge_index)

class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, aggr="mean"):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels, aggr=aggr)
        self.conv2 = SAGEConv(hidden_channels, out_channels, aggr=aggr)
```

- **What it demonstrates**: the main PyG API difference between GCN and GraphSAGE.

## Reference Tables

| Model | Best first use | Main control | Watch for |
|---|---|---|---|
| GCN | homogeneous node classification baseline | normalized convolution | over-smoothing, full-batch cost |
| GraphSAGE | inductive node prediction | aggregation function | sampler/fanout interactions |
| Jumping Knowledge | deeper GNNs | layer-output combination | extra complexity |

| Aggregator | Signal captured | Trade-off |
|---|---|---|
| Mean | average neighborhood context | may blur rare strong signals |
| Max | strongest local activation | can ignore broad weak evidence |
| Pool | learned summary | heavier and easier to overfit |

## Key Takeaways

1. GCN and GraphSAGE are strong first baselines for node classification.
2. Aggregation choice changes what neighborhood information survives.
3. Dropout and depth tuning matter because graph neighborhoods amplify overfitting and smoothing.
4. Inspect class-level metrics, not just global accuracy.
5. PyG layer classes expose most architecture choices through compact APIs.

## Connects To

- **Ch 2**: extends learned embeddings into supervised models.
- **Ch 4**: replaces uniform aggregation with attention.
- **Ch 7**: revisits GraphSAGE-style sampling at scale.
