# Chapter 1: Discovering Graph Neural Networks

## Core Idea

Use a GNN when the graph structure is part of the predictive signal. The chapter builds the basic decision model for representing entities and relations, choosing graph learning tasks, and understanding message passing.

## Frameworks Introduced

- **GNN fit criteria**
  - When to use: relationships, interdependencies, sparsity, or nonlocal effects drive the target.
  - How: compare a graph representation against a tabular baseline; verify that edges encode useful signal; define whether the task is node, edge, graph, or generation.
- **GNN project mental model**
  - When to use: starting a new graph ML project.
  - How: source data -> graph representation -> features and embeddings -> model -> training loop -> trained model.
- **Message passing**
  - When to use: reasoning about how information moves through a GNN.
  - How: each node receives transformed neighbor information, aggregates it, and updates its representation.

## Key Concepts

- **Graph**: a set of nodes and edges representing entities and relationships.
- **Node feature**: attributes attached to nodes and used as model input.
- **Edge feature**: attributes attached to relations, such as type, weight, or timestamp.
- **Node prediction**: predict a label or value for each node.
- **Edge prediction**: predict existence, label, or weight of edges.
- **Graph prediction**: classify or regress over whole graphs.
- **Representation learning**: learn vectors that preserve useful structure and attributes.
- **Message passing**: iterative neighborhood aggregation and update.

## Mental Models

- Use graph learning when the edge pattern explains outcomes that features alone miss.
- Think of a GNN layer as one hop of information exchange; model depth controls how far information can travel.
- Treat tabular ML as a baseline; a GNN should earn its complexity with graph-derived lift.
- Model construction is a data modeling problem before it is an architecture problem.

## Anti-patterns

- **Graph by decoration**: adding edges that have no plausible predictive relationship.
- **Ignoring task type**: using node classification patterns for link prediction or graph classification without reframing data and splits.
- **Overlooking leakage**: allowing future or target-derived edges/features into training.

## Code Examples

```python
# Canonical PyG data object shape for a homogeneous graph.
from torch_geometric.data import Data

data = Data(
    x=node_features,          # [num_nodes, num_node_features]
    edge_index=edge_index,    # [2, num_edges]
    edge_attr=edge_features,  # optional
    y=labels,                 # node, edge, or graph labels
)
```

- **What it demonstrates**: the minimum representation decisions every GNN project must make.

## Reference Tables

| Task | Predicts | Typical examples | Common model family |
|---|---|---|---|
| Node classification/regression | node labels/values | fraud users, product category | GCN, GraphSAGE, GAT |
| Link prediction | edge existence/score | recommendations, co-purchase, knowledge graphs | GAE, VGAE, encoder-decoder |
| Graph classification/regression | graph labels/values | molecules, documents, circuits | graph pooling GNNs |
| Graph generation | new graph structures | molecules, synthetic networks | generative GNNs, VGAE variants |

## Key Takeaways

1. Use GNNs when relational structure is predictive.
2. Define node, edge, graph, and feature semantics before model selection.
3. Message passing is the central operational model behind GNNs.
4. A graph can encode sparse, high-dimensional, and nonlocal dependencies that tabular layouts hide.
5. GNN adoption should be justified against simpler baselines.

## Connects To

- **Ch 2**: turns graph structure into embeddings.
- **Ch 3-5**: applies message passing to discriminative and generative tasks.
- **Ch 8**: expands representation choices into project planning.
