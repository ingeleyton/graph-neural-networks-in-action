---
name: graph-neural-networks-in-action
description: "Knowledge base from \"Graph Neural Networks in Action\" by Keita Broadwater and Namid Stillman. Use when applying practical GNN workflows for graph embeddings, message passing, GCN, GraphSAGE, GAT, graph autoencoders, dynamic graphs, scaling, PyTorch Geometric, and graph project design."
allowed-tools:
  - Read
  - Grep
argument-hint: [topic, framework name, or chapter number]
---

# Graph Neural Networks in Action
**Author**: Keita Broadwater and Namid Stillman | **Pages**: ~370 | **Chapters**: 8 + 2 appendices | **Generated**: 2026-05-27

## How to Use This Skill

- **Without arguments** - load the core GNN project models and decision rules below.
- **With a topic** - ask about `Node2Vec`, `GraphSAGE`, `GAT`, `VGAE`, `NeighborLoader`, `dynamic graphs`, or another indexed topic; read the relevant chapter file before answering.
- **With chapter** - ask for `ch03`, `ch07`, or `appendix A`; load that file for detail.
- **Browse** - ask "what chapters do you have?" to see the full index.

When a topic is not covered in Core Frameworks below, read the relevant chapter file before answering.

---

## Core Frameworks & Mental Models

**GNN project pipeline**: Treat a GNN project as a graph-specific machine learning pipeline: raw data -> graph representation -> node/edge/global features -> embeddings or message-passing model -> training loop -> evaluation -> deployment/scaling. Use this pipeline when translating a business or scientific problem into a graph learning system.

**When to use a GNN**: Prefer a GNN when the relationships are predictive, not just descriptive. The strongest signals are implicit interdependencies, high-dimensional sparse neighborhoods, nonlocal interactions, or a need to predict over nodes, edges, or whole graphs. Do not reach for a GNN when independent tabular features explain the target well.

**Graph representation first**: Before choosing an architecture, define what nodes mean, what edges mean, whether the graph is directed/undirected, homogeneous/heterogeneous, static/dynamic, weighted/unweighted, and whether labels attach to nodes, edges, or whole graphs. Most GNN failures start as representation failures.

**Message passing mental model**: A GNN layer updates a node by aggregating information from its neighborhood and combining that signal with the node's current state. Use this model to reason about receptive field, over-smoothing, leakage, neighborhood sampling, and why graph topology affects predictions.

**Embeddings as graph-aware features**: Use Node2Vec or DeepWalk-style embeddings when you need fast structure-aware features, visualization, downstream classical ML, or a baseline. Use learned GNN embeddings when node features, labels, and inductive generalization matter.

**Transductive vs. inductive split**: A transductive method learns embeddings for nodes seen during training; an inductive method learns a reusable function for unseen nodes or graphs. Prefer inductive GNNs for production systems where new nodes or graphs appear after training.

**GCN vs. GraphSAGE**: Use GCN as a clean first message-passing baseline on moderately sized homogeneous graphs. Use GraphSAGE when you need inductive behavior, explicit aggregation choices, or mini-batch neighborhood sampling.

**Aggregation choice**: Mean aggregation is stable and simple; max/pool aggregation can preserve strong local signals; LSTM-style aggregation is more expressive but heavier and order-sensitive. Pick aggregation based on the neighborhood signal, not just accuracy in one run.

**Depth trade-off**: More GNN layers expand the receptive field but increase over-smoothing, compute, and noise from distant nodes. Start shallow, measure validation performance, and add depth only when useful long-range dependencies exist.

**GAT attention model**: Use graph attention when neighbor importance varies and the model should learn edge-local weighting rather than treating all neighbors equally. Prefer GAT/GATv2 for fraud, review, recommendation, or interaction graphs where some relations carry stronger evidence.

**Attention is not automatic interpretability**: Attention weights can help diagnose which neighbors influence updates, but they are learned mechanisms, not guaranteed causal explanations. Validate attention-based claims with domain checks and baselines.

**Graph autoencoder pattern**: Use a graph autoencoder when the task is reconstructing or predicting edges, compressing graph structure into latent variables, or learning graph representations without direct labels. Use a variational graph autoencoder when uncertainty and generative sampling matter.

**Link prediction framing**: Convert edge existence into a supervised signal with positive observed edges and negative sampled edges. Control leakage carefully: edge splits must prevent validation/test edges from appearing in training message-passing structure when that would inflate results.

**Dynamic graph framing**: For spatiotemporal problems, define whether time changes node attributes, edge attributes, edge existence, or all three. Combine graph encoders with temporal memory when the relation pattern evolves across snapshots.

**Neural relational inference mental model**: Use NRI-style approaches when latent relations must be inferred from trajectories, especially physical or pose data. Think encoder for latent interaction graph, decoder for future dynamics.

**Scaling diagnosis**: Scale problems usually come from graph size, neighborhood explosion, dense representations, full-batch training, feature storage, or edge sampling. Diagnose with memory footprint, wall-clock time, GPU utilization, data-loading latency, and neighbor fanout before changing models.

**Seven scaling levers**: Hardware, data representation, GNN algorithm, mini-batching/sampling, parallel/distributed processing, remote storage, and graph coarsening. Choose the smallest lever that addresses the measured bottleneck.

**NeighborLoader pattern**: Use neighborhood mini-batching when full-batch training is too large. Tune fanout per layer because fanout controls both receptive field and memory cost.

**Project design rule**: Spend real design time on schema, graph construction, instance models, feature definitions, leakage checks, and refactoring before training. GNN projects are data-model projects before they are neural-network projects.

---

## Chapter Index

| # | Title | Key Frameworks |
|---|-------|----------------|
| [ch01](chapters/ch01-discovering-graph-neural-networks.md) | Discovering graph neural networks | GNN fit criteria, graph learning tasks, message passing |
| [ch02](chapters/ch02-graph-embeddings.md) | Graph embeddings | Node2Vec, GNN embeddings, transductive vs. inductive |
| [ch03](chapters/ch03-graph-convolutional-networks-and-graphsage.md) | Graph convolutional networks and GraphSAGE | GCN, GraphSAGE, aggregation, dropout, depth |
| [ch04](chapters/ch04-graph-attention-networks.md) | Graph attention networks | GAT, GATv2, NeighborLoader, imbalance handling |
| [ch05](chapters/ch05-graph-autoencoders.md) | Graph autoencoders | GAE, VGAE, link prediction, molecular generation |
| [ch06](chapters/ch06-dynamic-graphs-spatiotemporal-gnns.md) | Dynamic graphs: Spatiotemporal GNNs | temporal graphs, dynamic GAT, NRI, GRU decoder |
| [ch07](chapters/ch07-learning-and-inference-at-scale.md) | Learning and inference at scale | scaling diagnosis, sampling, DDP, remote storage, coarsening |
| [ch08](chapters/ch08-considerations-for-gnn-projects.md) | Considerations for GNN projects | project planning, graph schema, ETL, PyG loading |
| [appA](chapters/appA-discovering-graphs.md) | Discovering graphs | graph properties, graph data structures, graph tools |
| [appB](chapters/appB-installing-and-configuring-pytorch-geometric.md) | Installing and configuring PyTorch Geometric | PyG setup, platform notes, compatibility |

## Topic Index

- **Aggregation** -> ch03
- **Amazon Products / ogbn-products** -> ch03, ch05, ch07
- **Class imbalance** -> ch04
- **Data pipeline** -> ch08
- **Dynamic graphs** -> ch06
- **GCN / GCNConv** -> ch02, ch03, ch04, ch05
- **Graph attention / GAT / GATv2** -> ch04, ch06
- **Graph autoencoder / GAE / VGAE** -> ch05
- **Graph coarsening** -> ch07
- **Graph construction / schema** -> ch08, appA
- **GraphSAGE / SAGEConv** -> ch03
- **Gumbel-Softmax** -> ch06
- **Link prediction** -> ch05
- **Message passing** -> ch01, ch02, ch03
- **Molecular graphs** -> ch05
- **NeighborLoader / sampling** -> ch04, ch07
- **Neural relational inference / NRI** -> ch06
- **Node2Vec** -> ch02
- **Over-smoothing** -> ch04
- **PyTorch Geometric / PyG** -> ch02, ch03, ch04, ch05, ch07, ch08, appB
- **Remote storage** -> ch07
- **Spatiotemporal GNNs** -> ch06
- **Transductive vs. inductive** -> ch02

## Supporting Files

- [glossary.md](glossary.md) - key terms with compact definitions
- [patterns.md](patterns.md) - design and implementation patterns
- [cheatsheet.md](cheatsheet.md) - quick decision rules and comparison tables

---

## Scope & Limits

This skill covers the book content only. For hands-on implementation, combine it with the active project code, current PyTorch Geometric documentation, and local environment checks.
