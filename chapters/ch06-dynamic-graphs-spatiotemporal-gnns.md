# Chapter 6: Dynamic Graphs: Spatiotemporal GNNs

## Core Idea

Dynamic graph problems add time to graph structure, features, or both. The chapter frames pose estimation and neural relational inference as problems where graph relations and temporal memory must be modeled together.

## Frameworks Introduced

- **Spatiotemporal graph framing**
  - When to use: nodes and relations evolve through time.
  - How: define graph snapshots or temporal edges, then combine spatial message passing with temporal models.
- **Dynamic GAT**
  - When to use: relation importance changes across time.
  - How: apply attention over dynamic neighborhoods or snapshot-specific graph structure.
- **Neural relational inference (NRI)**
  - When to use: latent interactions must be inferred from observed trajectories.
  - How: encode trajectories into relation logits, sample/relax edge types, decode future states with recurrent dynamics.
- **Encoder-decoder with memory**
  - When to use: future state depends on past node states and interactions.
  - How: GNN encoder captures relations; GRU/RNN decoder carries temporal state.

## Key Concepts

- **Dynamic graph**: graph whose features, edges, or nodes vary over time.
- **Spatiotemporal GNN**: model combining graph structure and temporal sequence modeling.
- **Pose estimation**: predicting positions or movement of connected body parts.
- **NRI**: method for inferring latent interaction graphs from trajectory data.
- **GRU**: recurrent unit used to model temporal memory.
- **Temporal adjacency matrix**: adjacency that changes or is indexed by time.
- **Gumbel-Softmax**: differentiable relaxation for sampling discrete relations.

## Mental Models

- First ask what changes with time: features, edges, edge weights, or graph membership.
- Use graph structure for spatial coupling and recurrent/temporal layers for memory.
- NRI is useful when the graph is not fully observed but can be inferred from motion.
- Temporal train/test splits must respect time order to avoid future leakage.

## Anti-patterns

- **Flattening time away**: treating temporal snapshots as independent static graphs when dynamics drive the target.
- **Future leakage**: using future edges or states in training features for past predictions.
- **Unjustified latent relations**: interpreting inferred relations as real physical edges without validation.

## Code Examples

```python
class SpatioTemporalBlock(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.gnn = GATConv(in_channels, hidden_channels)
        self.gru = torch.nn.GRU(hidden_channels, hidden_channels, batch_first=True)

    def forward(self, x_seq, edge_index_seq):
        spatial = []
        for x_t, edge_index_t in zip(x_seq, edge_index_seq):
            spatial.append(self.gnn(x_t, edge_index_t).relu())
        h = torch.stack(spatial, dim=1)
        out, _ = self.gru(h)
        return out
```

- **What it demonstrates**: the core pattern of spatial message passing followed by temporal memory.

## Reference Tables

| Dynamic element | Representation | Model implication |
|---|---|---|
| Node features change | snapshot feature tensors | temporal feature encoder |
| Edges change | time-indexed edge_index | dynamic message passing |
| Edge weights/types change | temporal edge attributes | relation-aware layers |
| Latent relations | inferred adjacency | NRI-style encoder-decoder |

## Key Takeaways

1. Dynamic graph modeling starts by defining what evolves over time.
2. Spatiotemporal GNNs combine graph propagation with sequence memory.
3. NRI infers hidden relation structure from observed trajectories.
4. Gumbel-Softmax supports differentiable discrete relation choices.
5. Evaluation splits must protect temporal causality.

## Connects To

- **Ch 4**: uses attention for relation weighting.
- **Ch 5**: reuses encoder-decoder and latent-variable ideas.
- **Ch 7**: dynamic graphs amplify scaling challenges.
