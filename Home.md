# torontorch

**torontorch** is a small, PyTorch-inspired tensor and automatic-differentiation library for Java. It gives you
n-dimensional `float` tensors, reverse-mode autograd, a handful of neural-network layers and loss functions, dataset
loaders, and optional CUDA acceleration, with no dependencies beyond the JDK (and JCuda if you use a GPU).

```java
import tensor.Tensor;
import tensor.TensorOps;

Tensor x = new Tensor(new int[]{3}, new float[]{1f, 2f, 3f}, true);   // requiresGrad = true
Tensor w = new Tensor(new int[]{3}, new float[]{4f, 5f, 6f}, true);

Tensor y = TensorOps.dot(x, w);   // 1*4 + 2*5 + 3*6 = 32
y.backward();

x.getGrad();   // [4, 5, 6]
w.getGrad();   // [1, 2, 3]
```

## Where to start

| If you want to... | Read |
|---|---|
| Add torontorch to a project | [Installation](Installation) |
| See a complete first program | [Quickstart](Quickstart) |
| Know what is different from PyTorch | [PyTorch Differences](PyTorch-Differences) |
| Train a real model | [Tutorial: Training an MNIST Classifier](Tutorial-MNIST) |
| Fix an error message | [Troubleshooting](Troubleshooting) |

## Documentation

### Core
- [Tensor](Tensor): the `tensor.Tensor` class: construction, indexing, views, gradients.
- [Tensor Operations](Tensor-Operations): `tensor.TensorOps`: arithmetic, `matmul`, `exp`, `log`, `relu`, `mean`, ...
- [Autograd](Autograd): how `backward()`, gradient accumulation and `zeroGrad()` behave.
- [Devices](Devices): `tensor.Device`, CPU, and CUDA.

### Neural networks (`nn`)
- [nn.Module](nn-Module): the base class for layers and models.
- [nn.Linear](nn-Linear)
- [nn.Sequential](nn-Sequential)
- [nn.Embedding](nn-Embedding)
- [Activation layers](nn-Activations): `nn.ReLU`, `nn.Softmax`, `nn.LogSoftmax`.
- [nn.Functions](nn-Functions): `softmax`, `log_softmax`, `cross_entropy_loss`, `mse_loss`, `one_hot`, `relu`.

### Data and I/O
- [Data Loading](Data-Loading): `Dataloader`, `MNISTLoader`, `CSVLoader`, and the helpers in `data.Utilities`.
- [Saving and Loading](Saving-and-Loading): saving tensors and models to streams and files.

### Tools
- [Visualization](Visualization): the `gui` package: plot graphs and watch hardware usage.
- [Examples](Examples): the bundled demos and the MNIST demo repository.

## Conventions used in these docs

- Shapes are written as arrays, for example `[3, 1]` is a column with three rows and one column.
- A tensor is **row-major**: for shape `[rows, cols]` the element at `[i, j]` is stored at index `i * cols + j`.
- Every number is a 32-bit `float`. There is no integer or double tensor type. Class labels are stored as floats.
- Examples import classes explicitly. `import nn.*;` is ambiguous because it also matches `java.lang.Module`, so
  always write `import nn.Module;`.
- Method and parameter names follow the source code. Some intentionally mirror PyTorch's `snake_case`
  (`cross_entropy_loss`, `log_softmax`, `add_`), and others use Java's `camelCase` (`requiresGrad`, `zeroGrad`).

## Project links

- Source and releases: <https://github.com/Finay/torontorch>
- A complete example project: <https://github.com/Finay/torontorch-mnist-demo>
