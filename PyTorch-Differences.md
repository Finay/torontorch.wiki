# PyTorch Differences

torontorch borrows PyTorch's ideas and many of its names, but it is much smaller. This page lists what maps across
directly, what is different, and what does not exist yet.

## Quick mapping

| PyTorch | torontorch |
|---|---|
| `torch.tensor(data)` | `new Tensor(shape, data)` |
| `torch.zeros(shape)` | `Tensor.zeroes(shape, device, requiresGrad)` (note the spelling) |
| `torch.ones(shape)` | `Tensor.ones(shape, device, requiresGrad)` |
| `torch.randn(shape)` | `Tensor.random(shape, device, requiresGrad)` |
| `x.shape` | `x.getShape()` |
| `x.requires_grad` | `x.requiresGrad()` |
| `x.grad` | `x.getGrad()` (`null` until a backward pass) |
| `x.T`, `x.transpose(0, 1)` | `x.transpose()` (reverses **all** dimensions) |
| `x.contiguous()` | `x.contiguous()` |
| `x[i, j]` | `x.get(new int[]{i, j})` |
| `loss.backward()` | `loss.backward()` |
| `optimizer.zero_grad()` | `param.zeroGrad()` for each parameter |
| `torch.add(a, b)` / `a + b` | `TensorOps.add(a, b)` |
| `torch.matmul(a, b)` / `a @ b` | `TensorOps.matmul(a, b)` (2-D only) |
| `torch.dot(a, b)` | `TensorOps.dot(a, b)` (returns shape `[1]`) |
| `a.add_(b)` | `TensorOps.add_(a, b)` (not allowed if either requires grad) |
| `torch.exp`, `torch.log`, `torch.relu`, `x.mean()` | `TensorOps.exp`, `log`, `relu`, `mean` |
| `nn.Module` | `nn.Module` (`forward` is called directly) |
| `nn.Linear`, `nn.Embedding`, `nn.Sequential` | same names, different shapes (see below) |
| `nn.ReLU`, `nn.Softmax`, `nn.LogSoftmax` | same names |
| `F.cross_entropy`, `F.mse_loss`, `F.softmax`, `F.log_softmax`, `F.one_hot`, `F.relu` | `Functions.cross_entropy_loss`, `mse_loss`, `softmax`, `log_softmax`, `one_hot`, `relu` |
| `torch.save(model.state_dict(), path)` | `model.toFile(path)` |
| `model.load_state_dict(torch.load(path))` | `model.fromFile(path)` |
| `x.to("cuda")` | create the tensor with `Device.CUDA` (no `to`) |
| `DataLoader` | `data.Dataloader` and subclasses |

## Differences you will notice first

### Operations are static methods, not operators

Java has no operator overloading, so write `TensorOps.add(a, b)`, not `a + b`.

### No broadcasting

`add`, `subtract`, `multiply`, `divide`, `dot` and the in-place ops need **equal shapes**. Use
`TensorOps.broadcast(shape, scalarTensor)` to expand a single value. See [Tensor Operations](Tensor-Operations).

### Layers work on one example, as a column

In PyTorch, `nn.Linear(in, out)` maps `[N, in]` to `[N, out]`. In torontorch, `Linear` maps a `[in, 1]` column to an
`[out, 1]` column, and the weight matrix is `[out, in]`. There is no batch dimension in the layers, and `matmul` is
2-D only. To train on a batch, loop over the examples and combine their losses, then call `backward()` once. The
pattern is in [Autograd](Autograd#minibatches-without-batched-tensors).

`Embedding` is also matrix-based: the table is `[dim, num]` and the input is one-hot columns, not integer indices.

### Softmax and normalization cover the whole tensor

`Functions.softmax`, `log_softmax` and `cross_entropy_loss` operate over **all elements**, since there is no `dim`
argument. Use a `[classes, 1]` column per example.

### Targets for the loss are distributions, not class indices

`cross_entropy_loss(logits, target)` takes a one-hot **tensor of the same shape** as the logits, not an integer class
id as `F.cross_entropy` does.

### The optimizer is yours to write

There is no `torch.optim`. A gradient-descent step is a short helper that writes into the parameter's storage;
see [Autograd](Autograd#updating-parameters). Gradients **accumulate** on leaf tensors across `backward()` calls, as in
PyTorch, so clear them with `zeroGrad()` after each step.

### `backward()` on a scalar means shape `[1]`

Reductions such as `mean` and `dot` return a `[1]` tensor. `backward()` works on any single-element tensor.

## Not in torontorch (yet)

| PyTorch feature | Status |
|---|---|
| Data types other than `float` | Not available. Everything is 32-bit float, including class labels. |
| `torch.no_grad()` / `eval()` | Not available. Everything that touches a tensor requiring grad is recorded. |
| `torch.optim` (SGD, Adam, ...) | Not available. Write the update yourself. |
| Batched `matmul`, `bmm`, convolutions, pooling | Not available. |
| Reshape, view, slicing, concatenation, indexing | Not available. Copy through `getStorage().toHostArray()` and build a new tensor. |
| Reductions along an axis (`sum(dim)`, `argmax`, ...) | Not available. `mean` and `dot` reduce everything. |
| Dropout, batch norm, layer norm, attention | Not available. |
| Multiple GPUs, `.to(device)` | CUDA uses GPU 0 only, and there is no device-transfer method. |
| `state_dict` with names | A model file is a flat sequence of parameters in a fixed order. |
| Higher-order derivatives | Not available. |

## Naming

Names follow whichever style the Java code uses:

- Classes and methods are Java-style: `Tensor`, `getShape()`, `requiresGrad()`, `zeroGrad()`, `parameters()`.
- Function names that mirror PyTorch keep its `snake_case`: `cross_entropy_loss`, `log_softmax`, `mse_loss`, `one_hot`,
  and the in-place `add_` and `subtract_`.
- Constructor parameters of layers are `in_features`, `out_features`, `num_embeddings`, `embedding_dim`, as in PyTorch.

See also: [Quickstart](Quickstart), [Tensor](Tensor), [nn.Linear](nn-Linear).
