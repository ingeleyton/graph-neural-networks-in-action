# Appendix B: Installing and Configuring PyTorch Geometric

## Core Idea

The appendix covers PyTorch Geometric setup and compatibility considerations. Treat installation as environment-specific and verify versions before running book examples.

## Frameworks Introduced

- **PyG environment check**
  - When to use: before running any chapter code.
  - How: verify Python, PyTorch, CUDA/CPU build, PyG version, and extension package compatibility.
- **Platform-specific installation**
  - When to use: installing on Windows, Linux, or macOS.
  - How: select commands matching OS, Python version, PyTorch version, and CUDA availability.
- **Compatibility troubleshooting**
  - When to use: import errors, missing compiled ops, or CUDA mismatch.
  - How: inspect installed versions and reinstall PyG packages for the matching PyTorch wheel index.

## Key Concepts

- **PyTorch Geometric (PyG)**: Python library for graph deep learning.
- **CUDA build**: PyTorch/PyG build tied to a specific GPU runtime.
- **CPU-only install**: installation path for machines without supported GPU acceleration.
- **Compiled extension**: package with native code that must match the PyTorch runtime.

## Mental Models

- PyG installation is constrained by PyTorch version first, then CUDA/CPU target.
- Many import errors are binary compatibility issues, not code issues.
- Reproduce environments with pinned versions when running book examples.

## Anti-patterns

- **Mixing wheel channels**: installing PyTorch and PyG extensions from incompatible indices.
- **Ignoring CUDA version**: GPU availability does not mean the installed packages match the runtime.
- **Skipping smoke tests**: installation should be validated with a small import and model run.

## Code Examples

```python
import torch
import torch_geometric
from torch_geometric.nn import GCNConv

print(torch.__version__)
print(torch_geometric.__version__)
```

- **What it demonstrates**: quick version smoke test.

## Key Takeaways

1. Match PyG packages to the installed PyTorch and CUDA/CPU target.
2. Verify imports before debugging model code.
3. Pin working environments for reproducible examples.
4. Treat platform differences as installation constraints, not modeling issues.

## Connects To

- **Ch 2-8**: all implementation chapters rely on PyG working correctly.
