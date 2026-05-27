# Chapter 2: Graph Embeddings

## Core Idea

Embeddings convert graph structure and features into vectors that downstream models can use. The chapter contrasts Node2Vec-style structural embeddings with GNN-learned embeddings and clarifies transductive versus inductive behavior.

## Frameworks Introduced

- **Node2Vec embedding workflow**
  - When to use: fast structural baseline, graph visualization, or classical ML features.
  - How: generate biased random walks, train skip-gram-style embeddings, visualize or feed vectors into a classifier.
- **GNN embeddings**
  - When to use: node features, labels, and generalization to unseen nodes matter.
  - How: train graph convolution layers that combine topology and node attributes.
- **Transductive vs. inductive methods**
  - When to use: deciding whether a trained representation must handle new nodes/graphs.
  - How: transductive methods learn embeddings for observed nodes; inductive models learn functions reusable on new graph data.

## Key Concepts

- **Embedding**: a dense vector representation that captures useful graph properties.
- **Node2Vec**: a random-walk embedding method with controls for breadth-first vs. depth-first exploration.
- **Random walk**: a sampled path through neighboring nodes.
- **UMAP/t-SNE**: dimensionality reduction methods for visualization.
- **Semi-supervised learning**: learning from a graph with labels for only part of the nodes.
- **Transductive learning**: learning tied to the specific graph observed during training.
- **Inductive learning**: learning a reusable mapping for unseen nodes or graphs.

## Mental Models

- Use Node2Vec when structure alone may separate classes and you need a low-cost baseline.
- Use GNN embeddings when attributes and neighborhood signals should interact during training.
- Think of Node2Vec as "walk context similarity"; think of a GNN as "feature transformation plus neighbor aggregation."
- Separate visualization quality from predictive value; a pretty 2D plot is not a validated model.

## Anti-patterns

- **Treating embeddings as explanations**: vector proximity suggests similarity but does not explain causality.
- **Using transductive embeddings in production without refresh strategy**: new nodes will not have valid embeddings unless recomputed or inferred.
- **Skipping baseline comparison**: Node2Vec, random forest, and GNN baselines answer different questions.

## Code Examples

```python
from node2vec import Node2Vec

node2vec = Node2Vec(graph, dimensions=64, walk_length=30, num_walks=200)
model = node2vec.fit(window=10, min_count=1)
embedding = model.wv[str(node_id)]
```

- **What it demonstrates**: structural embeddings from random walks.

```python
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class SimpleGNN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)
```

- **What it demonstrates**: a learned embedding pipeline based on message passing.

## Reference Tables

| Choice | Strength | Limitation | Use when |
|---|---|---|---|
| Node2Vec | fast structural baseline | transductive and feature-light | topology alone is informative |
| GNN embeddings | combines features and structure | training and tuning cost | labels/features/neighborhoods interact |
| Random forest on embeddings | simple downstream baseline | ignores end-to-end graph learning | validating embedding usefulness |

## Key Takeaways

1. Embeddings are the bridge between graph structure and vector-based ML.
2. Node2Vec gives a useful first baseline for structural similarity.
3. GNN embeddings learn representations jointly with a task.
4. Transductive methods do not automatically generalize to new nodes.
5. Always evaluate embeddings against the actual downstream objective.

## Connects To

- **Ch 1**: builds on graph representation and message passing.
- **Ch 3**: expands GCN embeddings into full node classification models.
- **Ch 7**: revisits embedding and sampling choices under scale constraints.
