# Glossary

**Adjacency matrix** - Matrix representation of graph edges; usually sparse for real graphs. (App A)

**Aggregation** - Operation that combines neighbor messages into a node update. (Ch 3)

**Attention coefficient** - Learned weight assigned to a neighbor in graph attention. (Ch 4)

**Class imbalance** - Uneven target distribution, common in fraud/spam detection. (Ch 4)

**Decoder** - Component that maps latent graph representations to edge scores, features, or generated structure. (Ch 5)

**Dynamic graph** - Graph whose nodes, edges, features, or relations vary over time. (Ch 6)

**Edge feature** - Attribute attached to an edge, such as weight, relation type, or timestamp. (Ch 1)

**Edge index** - PyG tensor representation of source and target node indices for edges. (Ch 1, App A)

**Encoder** - Component that maps graph input into latent node or graph representations. (Ch 5)

**GAE** - Graph autoencoder; encoder-decoder architecture for graph reconstruction or link prediction. (Ch 5)

**GAT** - Graph attention network; learns neighbor weights during message passing. (Ch 4)

**GATv2** - More expressive GAT variant with dynamic attention behavior. (Ch 4)

**GCN** - Graph convolutional network; normalized neighborhood aggregation model. (Ch 3)

**GCNConv** - PyTorch Geometric layer implementing graph convolution. (Ch 3)

**Graph coarsening** - Reducing graph size while attempting to preserve important structure. (Ch 7)

**Graph prediction** - Task where labels attach to complete graphs. (Ch 1)

**Graph schema** - Definition of node types, edge types, attributes, and constraints. (Ch 8)

**GraphSAGE** - Inductive GNN architecture with configurable neighborhood aggregation. (Ch 3)

**GRU** - Recurrent neural network unit used for temporal memory. (Ch 6)

**Gumbel-Softmax** - Differentiable relaxation for sampling categorical latent variables. (Ch 6)

**HeteroData** - PyG data object for heterogeneous graphs with multiple node or edge types. (Ch 8)

**Inductive learning** - Learning a function that can generalize to unseen nodes or graphs. (Ch 2)

**Link prediction** - Predicting whether an edge exists or should exist between nodes. (Ch 5)

**Message passing** - GNN mechanism where nodes exchange, aggregate, and update information. (Ch 1, Ch 3)

**Molecular graph** - Graph representation of atoms and bonds. (Ch 5)

**NeighborLoader** - PyG loader for sampled neighborhood mini-batches. (Ch 4, Ch 7)

**Neighborhood explosion** - Rapid growth in sampled/computed nodes as depth and fanout increase. (Ch 7)

**Node feature** - Attribute vector attached to a node. (Ch 1)

**Node2Vec** - Random-walk-based graph embedding method. (Ch 2)

**NRI** - Neural relational inference; infers latent interaction graphs from trajectories. (Ch 6)

**Over-smoothing** - GNN failure mode where node representations become too similar. (Ch 4)

**PyTorch Geometric (PyG)** - Python library for graph neural networks. (App B)

**Random walk** - Sampled sequence of neighboring nodes used by methods such as Node2Vec. (Ch 2)

**SAGEConv** - PyG layer implementing GraphSAGE aggregation. (Ch 3)

**Spatiotemporal GNN** - GNN architecture combining graph structure with temporal dynamics. (Ch 6)

**Transductive learning** - Learning representations tied to nodes observed during training. (Ch 2)

**VGAE** - Variational graph autoencoder; probabilistic latent graph autoencoder. (Ch 5)
