# Chapter 5: Graph Autoencoders

## Core Idea

Graph autoencoders learn latent graph representations that can reconstruct or predict edges. The chapter moves from discriminative node prediction to generative and link prediction tasks, including VGAEs and molecular graph generation.

## Frameworks Introduced

- **Graph autoencoder (GAE)**
  - When to use: unsupervised or self-supervised link prediction.
  - How: encode nodes with a GNN, decode edge scores from latent vectors, train with positive and negative edges.
- **Variational graph autoencoder (VGAE)**
  - When to use: latent uncertainty, sampling, or generative behavior matters.
  - How: encoder predicts mean and log variance; sampling uses reparameterization; decoder scores links.
- **Link prediction split**
  - When to use: evaluating edge reconstruction or recommendation.
  - How: split edges into train/validation/test; sample negative edges; avoid leakage from held-out edges.
- **Molecular graph generation**
  - When to use: graphs represent atoms and bonds and valid structure matters.
  - How: model node/edge structure while enforcing chemistry-specific validity constraints.

## Key Concepts

- **Generative model**: model that learns to produce or reconstruct data.
- **Discriminative model**: model that predicts labels or values.
- **Encoder**: maps graph input into latent node representations.
- **Decoder**: scores or reconstructs edges/structure from latent vectors.
- **Negative sampling**: creates non-edge examples for link prediction.
- **Inner product decoder**: scores a link by vector similarity.
- **Reparameterization trick**: enables gradient-based training through stochastic latent variables.
- **Molecular graph**: graph where atoms are nodes and bonds are edges.

## Mental Models

- Use a GAE when "should these nodes connect?" is the central question.
- Use a VGAE when you need a distribution over latent representations, not one deterministic embedding.
- Think of link prediction as recommendation over edges.
- Treat negative sampling and edge splits as part of the model, not a preprocessing detail.

## Anti-patterns

- **Leaky edge splits**: training message passing over edges that are supposed to be predicted.
- **Unbalanced negatives**: creating unrealistic non-edges that make the task too easy.
- **Ignoring domain validity in generation**: generated molecular graphs must satisfy chemical constraints.

## Code Examples

```python
from torch_geometric.nn import GCNConv, VGAE
from torch_geometric.utils import negative_sampling

class VariationalGCNEncoder(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, latent_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.mu = GCNConv(hidden_channels, latent_channels)
        self.logvar = GCNConv(hidden_channels, latent_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        return self.mu(x, edge_index), self.logvar(x, edge_index)

model = VGAE(VariationalGCNEncoder(num_features, 64, 32))
```

- **What it demonstrates**: VGAE encoder structure in PyG.

## Reference Tables

| Architecture | Latent type | Main task | Use when |
|---|---|---|---|
| GAE | deterministic | link prediction/reconstruction | edge prediction is enough |
| VGAE | probabilistic | link prediction/generation | uncertainty or sampling matters |
| Molecular GNN generator | structured/probabilistic | valid molecule creation | domain constraints govern output |

## Key Takeaways

1. GAEs convert graph learning into encoder-decoder reconstruction.
2. Link prediction requires careful positive/negative edge handling.
3. VGAEs add uncertainty and generative sampling through latent distributions.
4. Molecular graph generation is constrained graph generation, not arbitrary edge creation.
5. Evaluation must match the edge prediction or generation objective.

## Connects To

- **Ch 3**: reuses GCN encoders from node prediction.
- **Ch 6**: combines encoder-decoder thinking with temporal dynamics.
- **Ch 8**: edge definitions and schemas control whether link prediction is meaningful.
