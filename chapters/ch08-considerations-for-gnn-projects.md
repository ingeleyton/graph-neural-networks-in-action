# Chapter 8: Considerations for GNN Projects

## Core Idea

Successful GNN projects depend on project definition, graph schema design, ETL, exploration, preprocessing, and validation before model training. The chapter turns graph ML into an end-to-end project workflow.

## Frameworks Introduced

- **GNN project planning**
  - When to use: before building a graph or selecting a model.
  - How: define objective, scope, prediction target, operational constraints, evaluation metrics, and success criteria.
- **Graph model design**
  - When to use: converting domain data into graph form.
  - How: choose node types, edge types, feature sources, labels, temporal boundaries, and instance models.
- **Graph data pipeline**
  - When to use: preparing raw non-graph data for PyG.
  - How: ETL -> graph construction -> EDA/visualization -> preprocessing -> `Data`/`HeteroData` loading.
- **Testing and refactoring**
  - When to use: graph construction evolves during development.
  - How: test schemas, feature completeness, edge counts, label leakage, splits, and reproducibility.

## Key Concepts

- **Project objective**: the specific prediction or decision the system supports.
- **Scope**: what graph data and behavior are included or excluded.
- **Graph schema**: node/edge types, properties, and constraints.
- **Instance model**: concrete graph instance produced from a schema and data slice.
- **ETL**: extract, transform, load process that creates the graph-ready dataset.
- **EDA**: exploratory analysis of node/edge distributions and structure.
- **PyG preprocessing**: converting graph data into tensors and PyG objects.

## Mental Models

- A graph schema is a product decision and a modeling decision.
- Start from the prediction target and work backward to nodes, edges, features, labels, and splits.
- EDA should cover both tabular features and graph structure.
- Treat graph construction as code that needs tests, not as one-off data wrangling.

## Anti-patterns

- **Architecture-first project**: choosing GAT/GCN before defining the graph.
- **Schema drift without tests**: changing node/edge semantics breaks comparability.
- **Unclear temporal boundary**: mixing future interactions into current labels.
- **No non-GNN baseline**: impossible to know whether graph complexity is justified.

## Code Examples

```python
from torch_geometric.data import HeteroData

data = HeteroData()
data["user"].x = user_features
data["item"].x = item_features
data["user", "reviews", "item"].edge_index = review_edges
data["item", "co_purchased", "item"].edge_index = co_purchase_edges
```

- **What it demonstrates**: representing multi-type graph schemas in PyG.

## Reference Tables

| Design question | Decision to make | Failure if skipped |
|---|---|---|
| What is a node? | entity granularity | duplicated or missing signal |
| What is an edge? | relation semantics | meaningless propagation |
| What is the label? | prediction target | invalid training objective |
| What is time? | cutoff/snapshot policy | leakage |
| What is success? | metrics and baseline | no deployment decision |

## Key Takeaways

1. Define the project objective and graph schema before model work.
2. Build graph ETL as a reproducible pipeline.
3. Use EDA to inspect both features and topology.
4. Convert to PyG only after graph semantics are clear.
5. Test leakage, splits, and schema consistency continuously.

## Connects To

- **Ch 1**: expands the GNN project mental model.
- **Ch 7**: pipeline and representation choices affect scale.
- **Appendix A**: graph structures and tool choices support implementation.
