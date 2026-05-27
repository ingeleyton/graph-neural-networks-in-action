# Appendix A: Discovering Graphs

## Core Idea

The appendix provides graph fundamentals that support GNN project decisions: graph properties, node/edge characteristics, data structures, databases, compute engines, and graph libraries.

## Frameworks Introduced

- **Graph property checklist**
  - When to use: defining a dataset or selecting tools.
  - How: classify direction, weights, density, connectivity, heterogeneity, bipartite structure, cycles, and temporal behavior.
- **Graph exposure model**
  - When to use: deciding how systems represent or serve graph data.
  - How: distinguish relational tables, graph databases, graph compute engines, and GNN libraries.
- **Notation discipline**
  - When to use: writing or reading GNN equations.
  - How: map nodes, edges, adjacency matrices, degree matrices, features, and labels consistently.

## Key Concepts

- **Adjacency matrix**: matrix representation of edges.
- **Edge list**: list of node pairs representing edges.
- **Property graph**: graph with properties attached to nodes and edges.
- **Graph database**: database optimized for graph traversal/query.
- **Graph compute engine**: framework for large-scale graph analytics.
- **GNN library**: toolkit for graph neural network modeling.
- **Sparse matrix**: efficient representation for mostly empty matrices.

## Mental Models

- Choose representation based on operation: traversal, analytics, storage, or neural training.
- Edge list and sparse formats are natural for PyG and large sparse graphs.
- Graph databases solve query and traversal problems; they are not automatically GNN training systems.
- Notation consistency reduces implementation bugs in message-passing code.

## Anti-patterns

- **Dense matrix by default**: infeasible for large sparse graphs.
- **Tool category confusion**: using a graph database, compute engine, and GNN library interchangeably.
- **Ambiguous directionality**: forgetting whether edges should be directed changes the learning problem.

## Reference Tables

| Representation | Best for | Limitation |
|---|---|---|
| Edge list | ML preprocessing, sparse graphs | less direct for dense algebra |
| Adjacency matrix | algebra and small dense graphs | memory-heavy at scale |
| Property graph | rich node/edge attributes | conversion needed for tensor training |
| Relational tables | source system integration | graph semantics must be reconstructed |

## Key Takeaways

1. Graph fundamentals directly affect GNN model correctness.
2. Sparse representations are central to practical graph ML.
3. Tool choice depends on whether the job is query, analytics, or neural training.
4. Direction, weight, type, and time semantics must be explicit.

## Connects To

- **Ch 1**: provides graph basics for GNN reasoning.
- **Ch 7**: explains representation choices behind scaling.
- **Ch 8**: informs schema and pipeline design.
