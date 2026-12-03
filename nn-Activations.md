# Activation layers

```text
class nn.ReLU        extends nn.Module
class nn.Softmax     extends nn.Module
class nn.LogSoftmax  extends nn.Module
```

Parameter-free layers that apply a function to their input. They exist so the functions can be placed inside a
[`Sequential`](nn-Sequential). Each has a no-argument constructor, returns an empty list from `parameters()`, and
calls the matching function in [nn.Functions](nn-Functions).

| Layer | `forward(x)` | Output shape |
|---|---|---|
| `ReLU` | `max(0, x)`, element-wise | same as input |
| `Softmax` | `exp(x) / sum(exp(x))` | same as input |
| `LogSoftmax` | `log(softmax(x))`, computed stably | same as input |

## ReLU

```java
import nn.ReLU;
import tensor.Tensor;

ReLU relu = new ReLU();
Tensor out = relu.forward(new Tensor(new int[]{4, 1}, new float[]{-2f, 0f, 1f, 3f}));
out.getStorage().toHostArray();    // [0, 0, 1, 3]
```

The gradient is passed through where the input is greater than `0` and is `0` elsewhere.

## Softmax

Turns scores into probabilities that are positive and sum to 1.

```java
import nn.Softmax;
import tensor.Tensor;

Softmax softmax = new Softmax();
Tensor p = softmax.forward(new Tensor(new int[]{3, 1}, new float[]{1f, 2f, 3f}));
p.getStorage().toHostArray();      // [0.09003057, 0.24472848, 0.66524094]
```

The implementation subtracts the largest input before taking `exp`, so large scores such as `[1000, 2000]` do not
overflow.

> **The sum is over every element of the tensor**, not along an axis as in PyTorch. A `[10, 1]` column gives 10
> probabilities that sum to 1. A tensor with several columns is normalized as one big vector. Apply it one column at a
> time.

## LogSoftmax

`log(softmax(x))` computed directly in log space, which stays finite where `log(softmax(x))` would give `-Infinity`
or `NaN`:

```java
import nn.LogSoftmax;
import tensor.Tensor;

LogSoftmax logSoftmax = new LogSoftmax();
Tensor out = logSoftmax.forward(new Tensor(new int[]{3, 1}, new float[]{1f, 2f, 3f}));
out.getStorage().toHostArray();    // [-2.407606, -1.4076059, -0.40760595]
```

Every output is `<= 0`. The same normalization note as `Softmax` applies.

`Functions.cross_entropy_loss` already includes a log-softmax, so feed it **raw scores (logits)**, not the output of
`Softmax` or `LogSoftmax`. Use `LogSoftmax` when you want log-probabilities as an output.

## In a model

```java
import nn.Linear;
import nn.LogSoftmax;
import nn.Module;
import nn.ReLU;
import nn.Sequential;
import tensor.Device;
import tensor.Tensor;

Module classifier = new Sequential(new Module[]{
        new Linear(4, 8, Device.CPU),
        new ReLU(),
        new Linear(8, 3, Device.CPU),
        new LogSoftmax()
});

Tensor logProbs = classifier.forward(Tensor.ones(new int[]{4, 1}, Device.CPU, false));   // [3, 1], each <= 0
```

See also: [nn.Functions](nn-Functions), [nn.Sequential](nn-Sequential).
