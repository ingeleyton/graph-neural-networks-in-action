# Chapter 7: Learning and Inference at Scale

## Core Idea

Scaling GNNs is a systems problem as much as a modeling problem. The chapter organizes scale issues by root cause, symptoms, metrics, and seven concrete levers: hardware, representation, algorithm, sampling, distributed processing, remote storage, and coarsening.

## Frameworks Introduced

- **Scale diagnosis loop**
  - When to use: training or inference is slow, memory-bound, or unstable.
  - How: identify root cause, observe symptoms, measure bottleneck metrics, then choose an intervention.
- **Seven scaling techniques**
  - When to use: full-batch or naive training does not fit operational constraints.
  - How: evaluate hardware, data representation, GNN algorithm, batching/sampling, distributed execution, remote storage, and graph coarsening.
- **Mini-batching and sampling**
  - When to use: neighbor expansion makes full graph training infeasible.
  - How: sample nodes/subgraphs/neighborhoods while preserving enough context for learning.
- **Distributed data parallel pattern**
  - When to use: computation can be split across devices.
  - How: replicate model, shard batches/data, synchronize gradients.
- **Remote storage pattern**
  - When to use: graph/feature data exceeds local device memory.
  - How: keep features/graph partitions external and fetch needed batches.

## Key Concepts

- **Neighborhood explosion**: rapid growth in sampled nodes as layer depth and fanout increase.
- **Mini-batching**: training on subsets instead of the entire graph.
- **Neighbor sampling**: selecting a bounded number of neighbors per node/layer.
- **DistributedDataParallel (DDP)**: PyTorch approach for multi-device gradient synchronization.
- **Remote backend/storage**: external storage for graph topology or features.
- **Graph coarsening**: reducing graph size while preserving useful structure.
- **Sparse representation**: memory-efficient graph representation for low-density edges.

## Mental Models

- Measure before changing architecture; memory, IO, GPU utilization, and sampler latency point to different fixes.
- Fanout is a budget: higher fanout improves context but increases memory and time.
- Sparse representation is usually mandatory for large graphs.
- Coarsening and sampling trade exactness for tractability; validate the approximation.

## Anti-patterns

- **Buying hardware first**: without measuring, bigger machines can hide bad representation choices.
- **Dense adjacency by habit**: dense matrices are often impossible for real graph sizes.
- **Untuned sampling**: default fanouts can under-sample important neighborhoods or overload memory.
- **Distributed training without data pipeline readiness**: DDP will not fix slow data loading.

## Code Examples

```python
from torch_geometric.loader import NeighborLoader

train_loader = NeighborLoader(
    data,
    input_nodes=data.train_mask,
    num_neighbors=[20, 10, 5],
    batch_size=2048,
    shuffle=True,
)
```

- **What it demonstrates**: bounding neighborhood expansion by layer.

```python
model = torch.nn.parallel.DistributedDataParallel(
    model,
    device_ids=[local_rank],
)
```

- **What it demonstrates**: the high-level DDP wrapping step; real use also needs process group setup and distributed data loading.

## Reference Tables

| Symptom | Likely root cause | First lever |
|---|---|---|
| Out-of-memory | full graph, dense storage, high fanout | sparse format, sampling, smaller fanout |
| Low GPU utilization | data loader or remote fetch bottleneck | pipeline profiling, prefetching |
| Slow convergence | under-sampling or weak model | sampler tuning, algorithm choice |
| Long inference latency | large neighborhoods | cached embeddings, sampling, coarsening |

| Technique | Best for | Trade-off |
|---|---|---|
| Hardware | immediate memory/compute limits | cost |
| Representation | memory footprint | engineering work |
| Algorithm choice | complexity reduction | model behavior changes |
| Sampling | neighborhood explosion | approximation bias |
| DDP | compute parallelism | distributed complexity |
| Remote storage | data too large locally | IO latency |
| Coarsening | graph too large/noisy | information loss |

## Key Takeaways

1. GNN scale failures need bottleneck diagnosis, not guesswork.
2. Sampling is the default answer to neighborhood explosion.
3. Sparse graph representation is foundational for large data.
4. Distributed training helps only after data loading and batching are healthy.
5. Coarsening can make massive graphs tractable but must be validated.

## Connects To

- **Ch 3-4**: scales GCN, GraphSAGE, and GAT training patterns.
- **Ch 8**: data pipelines and graph schemas determine scale constraints.
- **Appendix A**: graph data structures explain representation costs.
