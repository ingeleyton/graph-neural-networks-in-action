# Graph Neural Networks in Action Skill

Agent skill built from **Graph Neural Networks in Action** by Keita Broadwater and Namid Stillman.

This repository packages a compact, navigable knowledge base for applying practical graph neural network workflows: graph representation, Node2Vec, GCN, GraphSAGE, GAT, graph autoencoders, dynamic graphs, scaling, PyTorch Geometric, and end-to-end GNN project design.

## What This Skill Helps With

- Decide when a GNN is justified over a tabular or classical ML baseline.
- Design graph schemas, node/edge features, labels, and leakage-safe splits.
- Choose between Node2Vec, GCN, GraphSAGE, GAT/GATv2, GAE, VGAE, and dynamic graph models.
- Use PyTorch Geometric concepts such as `Data`, `HeteroData`, `GCNConv`, `SAGEConv`, `GATConv`, `VGAE`, and `NeighborLoader`.
- Diagnose scaling issues in graph training and inference.
- Reference chapter-level mental models, implementation patterns, and quick decision tables.

## Repository Structure

```text
.
├── SKILL.md
├── README.md
├── cheatsheet.md
├── glossary.md
├── patterns.md
└── chapters/
    ├── ch01-discovering-graph-neural-networks.md
    ├── ch02-graph-embeddings.md
    ├── ch03-graph-convolutional-networks-and-graphsage.md
    ├── ch04-graph-attention-networks.md
    ├── ch05-graph-autoencoders.md
    ├── ch06-dynamic-graphs-spatiotemporal-gnns.md
    ├── ch07-learning-and-inference-at-scale.md
    ├── ch08-considerations-for-gnn-projects.md
    ├── appA-discovering-graphs.md
    └── appB-installing-and-configuring-pytorch-geometric.md
```

## Install

Clone this repository into your agent skills directory:

```bash
mkdir -p ~/.config/agents/skills
git clone https://github.com/ingeleyton/graph-neural-networks-in-action.git ~/.config/agents/skills/graph-neural-networks-in-action
```

For Claude Code-style skills, clone it into:

```bash
mkdir -p ~/.claude/skills
git clone https://github.com/ingeleyton/graph-neural-networks-in-action.git ~/.claude/skills/graph-neural-networks-in-action
```

## Usage

Ask your agent to use:

```text
graph-neural-networks-in-action
```

Examples:

```text
Use graph-neural-networks-in-action to decide whether my recommendation problem needs a GNN.
```

```text
Use graph-neural-networks-in-action and explain the trade-off between GCN, GraphSAGE, and GAT.
```

```text
Use graph-neural-networks-in-action for ch07 and help me diagnose a NeighborLoader scaling issue.
```

```text
Use graph-neural-networks-in-action to design a PyG schema for users, products, reviews, and co-purchases.
```

## Skill Contents

- **Core frameworks**: GNN project pipeline, message passing, model selection, scaling levers, and project design rules.
- **Chapter notes**: dense chapter-level files optimized for on-demand loading.
- **Glossary**: compact definitions for major graph ML and PyG terms.
- **Patterns**: reusable workflows for graph framing, baselines, link prediction, dynamic graphs, and scale diagnosis.
- **Cheatsheet**: model-choice tables, PyG API reminders, scaling levers, and evaluation checks.

## Publishing to GitHub

After creating a GitHub repository, run:

```bash
git remote add origin git@github.com:<user>/<repo>.git
git branch -M main
git push -u origin main
```

If you prefer HTTPS:

```bash
git remote add origin https://github.com/<user>/<repo>.git
git branch -M main
git push -u origin main
```

## Source and Scope

This skill is a synthesized study aid and practitioner reference derived from the book's concepts. It does not include the source PDF or raw book text. For exact wording, examples, errata, and full explanations, refer to the original Manning publication.

## Notes

- Generated on 2026-05-27.
- Intended for agent-assisted study, design review, and implementation planning.
- Always verify current PyTorch Geometric installation instructions against the active PyG/PyTorch versions in your environment.
