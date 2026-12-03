# nn.Module

```text
abstract class nn.Module
```

Base class for every layer and model. A module owns some **parameters** (tensors that require grad), turns an input
tensor into an output tensor with `forward`, and can save and load its parameters to a file.

> Always `import nn.Module;` explicitly. `import nn.*;` is ambiguous, because `java.lang.Module` is also in scope.

## Methods

```text
abstract Tensor forward(Tensor input)
abstract List<Tensor> parameters()
void toFile(String path) throws IOException
void fromFile(String path) throws IOException
```

| Method | Description |
|---|---|
| `forward(input)` | Computes the output for one input. Subclasses implement it with [`TensorOps`](Tensor-Operations) so gradients flow automatically. |
| `parameters()` | The tensors to train and to save, in a **fixed order**. Layers without parameters return an empty list. |
| `toFile(path)` | Writes every parameter, in order, to the file at `path`, replacing it. |
| `fromFile(path)` | Reads the file back into the existing parameters. The module must have the same architecture as the one that was saved. |

Unlike PyTorch, there is no `__call__`: call `module.forward(x)` directly. There is also no `train()`/`eval()` mode,
no `zero_grad()` on the module, and no `state_dict`. Use `parameters()` for all of those:

```java
import nn.Linear;
import nn.Module;
import tensor.Device;
import tensor.Tensor;

Module model = new Linear(3, 2, Device.CPU);

// clear every parameter's gradient
for (Tensor p : model.parameters()) {
    p.zeroGrad();
}
```

## Built-in modules

| Module | Parameters | Page |
|---|---|---|
| `Linear` | weights `[out, in]`, bias `[out, 1]` | [nn.Linear](nn-Linear) |
| `Embedding` | table `[dim, num]` | [nn.Embedding](nn-Embedding) |
| `Sequential` | those of its children | [nn.Sequential](nn-Sequential) |
| `ReLU`, `Softmax`, `LogSoftmax` | none | [Activation layers](nn-Activations) |

## Writing your own module

Extend `Module`, create your parameters with `requiresGrad = true`, and return them from `parameters()`:

```java
import nn.Module;
import tensor.Tensor;
import tensor.TensorOps;

import java.util.List;

/** Multiplies its input by one learnable number. */
public class Scale extends Module {
    private final Tensor factor;

    public Scale(float initial) {
        this.factor = new Tensor(new int[]{1}, new float[]{initial}, true);
    }

    @Override
    public Tensor forward(Tensor input) {
        // factor has one element, so expand it to the input's shape first
        return TensorOps.multiply(input, TensorOps.broadcast(input.getShape(), factor));
    }

    @Override
    public List<Tensor> parameters() {
        return List.of(factor);
    }
}
```

```java
import tensor.Tensor;

Scale scale = new Scale(3f);
Tensor out = scale.forward(new Tensor(new int[]{2}, new float[]{1f, 2f}));   // [3, 6]
out.backward(new Tensor(new int[]{2}, new float[]{1f, 1f}));
scale.parameters().get(0).getGrad();                                          // [3]  (1 + 2)
```

Combine custom and built-in modules by putting them in a [`Sequential`](nn-Sequential), or by calling their `forward`
methods yourself inside your own `forward`:

```java
import nn.Linear;
import nn.Module;
import nn.ReLU;
import tensor.Device;
import tensor.Tensor;

import java.util.ArrayList;
import java.util.List;

public class TwoLayerNet extends Module {
    private final Linear first = new Linear(4, 8, Device.CPU);
    private final Linear second = new Linear(8, 2, Device.CPU);
    private final ReLU relu = new ReLU();

    @Override
    public Tensor forward(Tensor input) {
        return second.forward(relu.forward(first.forward(input)));
    }

    @Override
    public List<Tensor> parameters() {
        List<Tensor> all = new ArrayList<>(first.parameters());
        all.addAll(second.parameters());
        return all;
    }
}
```

## Notes

- The order of `parameters()` is part of the file format. Do not reorder it between saving and loading. See
  [Saving and Loading](Saving-and-Loading).
- `parameters()` returns the tensors themselves, not copies, so updating them changes the model.
- A module does not track its own gradients. Gradients live on the parameter tensors; see [Autograd](Autograd).
