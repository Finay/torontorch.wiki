# nn.Linear

```text
class nn.Linear extends nn.Module

Linear(int in_features, int out_features, Device device)
Linear(int in_features, int out_features, Device device, Random random)
```

A fully connected layer. It applies a linear transformation to a **column vector**:

```text
output = weights × input + bias
```

## Parameters

| Name | Type | Description |
|---|---|---|
| `in_features` | `int` | Size of each input. |
| `out_features` | `int` | Size of each output. |
| `device` | `Device` | Where the weights and bias are created. |
| `random` | `Random` | Optional. Source of the initial weights; pass `new Random(seed)` for reproducible runs. A fresh unseeded `Random` is used if omitted. |

## Shapes

| Tensor | Shape |
|---|---|
| input | `[in_features, 1]` |
| output | `[out_features, 1]` |
| weights (`parameters().get(0)`) | `[out_features, in_features]` |
| bias (`parameters().get(1)`) | `[out_features, 1]` |

This differs from PyTorch, where the batch dimension comes first and the input is `[N, in_features]`. In torontorch a
`Linear` layer transforms **one example at a time**, passed as a column. See
[PyTorch Differences](PyTorch-Differences).

## Initialization

- **weights:** drawn from a normal distribution with mean 0 and standard deviation `sqrt(2 / in_features)` (He
  initialization, suited to ReLU networks).
- **bias:** all zeros.

Both require grad.

## Example

```java
import nn.Linear;
import tensor.Device;
import tensor.Tensor;

import java.util.Random;

Linear layer = new Linear(3, 2, Device.CPU, new Random(42));

Tensor x = new Tensor(new int[]{3, 1}, new float[]{1f, 2f, 3f});
Tensor y = layer.forward(x);

y.getShape();                             // [2, 1]
layer.parameters().get(0).getShape();     // [2, 3]  weights
layer.parameters().get(1).getShape();     // [2, 1]  bias
```

Setting the parameters by hand is a handy way to check a layer:

```java
import nn.Linear;
import tensor.Device;
import tensor.Tensor;

Linear layer = new Linear(3, 2, Device.CPU);
layer.parameters().get(0).getStorage().copyFromHost(new float[]{1f, 2f, 3f, 4f, 5f, 6f});
layer.parameters().get(1).getStorage().copyFromHost(new float[]{10f, 20f});

Tensor out = layer.forward(new Tensor(new int[]{3, 1}, new float[]{1f, 1f, 1f}));
out.getStorage().toHostArray();           // [16, 35]   (1+2+3+10, 4+5+6+20)
```

## Gradients

After `backward()` through the output, `parameters().get(0).getGrad()` holds the outer product of the upstream
gradient and the input, and `parameters().get(1).getGrad()` holds the upstream gradient. Gradients accumulate across
calls until you clear them with `zeroGrad()` (see [Autograd](Autograd)).

```java
import nn.Linear;
import tensor.Device;
import tensor.Tensor;

Linear layer = new Linear(3, 2, Device.CPU);
Tensor x = new Tensor(new int[]{3, 1}, new float[]{1f, 2f, 3f});

layer.forward(x).backward(new Tensor(new int[]{2, 1}, new float[]{1f, -2f}));

layer.parameters().get(0).getGrad();   // [[1, 2, 3], [-2, -4, -6]]
layer.parameters().get(1).getGrad();   // [[1], [-2]]
```

## Errors

| Input | Exception |
|---|---|
| a 1-D tensor such as `[3]` | `IllegalArgumentException("Shape Mismatch")` |
| the wrong number of rows | `IllegalArgumentException("Shape Mismatch")` |
| a matrix with more than one column, such as `[3, 4]` | `IllegalArgumentException("Tensor shapes do not match.")` (the `[out, 1]` bias cannot be added to an `[out, 4]` result) |

To process several examples, call `forward` once per example. See the [MNIST tutorial](Tutorial-MNIST).

See also: [nn.Module](nn-Module), [nn.Sequential](nn-Sequential), [Activation layers](nn-Activations).
