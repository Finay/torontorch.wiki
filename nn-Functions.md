# nn.Functions

```text
class nn.Functions
```

Stateless functions for building models and losses, the equivalent of `torch.nn.functional`. All are `static`, all
return new tensors, and all support autograd.

| Function | Returns | Description |
|---|---|---|
| [`softmax(input)`](#softmax) | same shape | Probabilities that sum to 1. |
| [`log_softmax(z)`](#log_softmax) | same shape | `log(softmax(z))`, numerically stable. |
| [`cross_entropy_loss(z, target)`](#cross_entropy_loss) | `[1]` | Classification loss from raw scores. |
| [`mse_loss(pred, target)`](#mse_loss) | `[1]` | Mean squared error. |
| [`one_hot(size, indexes, device, requires_grad)`](#one_hot) | `[size]` | One-hot or multi-hot vector. |
| [`relu(input)`](#relu) | same shape | `max(0, x)`. Same as `TensorOps.relu`. |

## softmax

```text
static Tensor softmax(Tensor input)
```

`exp(x_i) / Σ_j exp(x_j)`, with the largest input subtracted first so it cannot overflow. The sum runs over **all
elements** of the tensor (there is no axis argument). Use a `[n, 1]` column for one probability vector.

```java
import nn.Functions;
import tensor.Tensor;

Tensor p = Functions.softmax(new Tensor(new int[]{3, 1}, new float[]{1f, 2f, 3f}));
p.getStorage().toHostArray();    // [0.09003057, 0.24472848, 0.66524094]

// large scores are fine
Functions.softmax(new Tensor(new int[]{2, 1}, new float[]{1000f, 1000f}));   // [0.5, 0.5]
```

## log_softmax

```text
static Tensor log_softmax(Tensor z)
```

`z_i - max(z) - log Σ_j exp(z_j - max(z))`. It never forms a probability, so it stays finite when probabilities would
underflow to zero. Every output is `<= 0`.

```java
import nn.Functions;
import tensor.Tensor;

Functions.log_softmax(new Tensor(new int[]{3, 1}, new float[]{1f, 2f, 3f}));   // [-2.4076, -1.4076, -0.4076]
Functions.log_softmax(new Tensor(new int[]{3, 1}, new float[]{-300f, 0f, 300f}));   // [-600, -300, 0], no NaN
```

## cross_entropy_loss

```text
static Tensor cross_entropy_loss(Tensor z, Tensor target)
```

```text
loss = - Σ_i target_i · log_softmax(z)_i
```

| Parameter | Description |
|---|---|
| `z` | Raw, unnormalized scores ("logits") for **one** example. Do **not** apply `softmax` first. |
| `target` | The expected distribution over classes, normally a one-hot vector, with the **same shape** as `z`. |

Returns a tensor of shape `[1]`. The loss is `0` for a perfect, certain prediction, and large for a confident wrong
one. It is numerically stable: huge logit gaps give a finite loss rather than `NaN`.

The target must have the same shape as the scores. Because [`nn.Linear`](nn-Linear) produces `[classes, 1]` columns,
build a `[classes, 1]` target (`one_hot` returns a 1-D `[classes]` tensor, which would not match):

```java
import nn.Functions;
import tensor.Tensor;

Tensor logits = new Tensor(new int[]{3, 1}, new float[]{1f, 2f, 3f}, true);

float[] hot = new float[3];
hot[2] = 1f;                                              // the true class is 2
Tensor target = new Tensor(new int[]{3, 1}, hot);

Tensor loss = Functions.cross_entropy_loss(logits, target);
loss.get(new int[]{0});                                   // 0.40760595
loss.backward();
logits.getGrad();                                         // softmax(logits) - target = [0.0900, 0.2447, -0.3348]
```

For 1-D scores, `one_hot` produces a matching target:

```java
import nn.Functions;
import tensor.Device;
import tensor.Tensor;

Tensor scores = new Tensor(new int[]{3}, new float[]{1f, 2f, 3f});
Tensor loss = Functions.cross_entropy_loss(scores,
        Functions.one_hot(3, new int[]{2}, Device.CPU, false));
```

**Throws** `IllegalArgumentException` if the shapes differ.

To average over a batch, compute one loss per example and average them. See [Autograd](Autograd#minibatches-without-batched-tensors).

## mse_loss

```text
static Tensor mse_loss(Tensor pred, Tensor target)
```

The mean of the squared differences over **all** elements: `mean((target - pred)²)`. Returns `[1]`. `pred` and
`target` must have the same shape, or `IllegalArgumentException` is thrown. Gradients flow to `pred` (and to `target`
if it requires grad).

```java
import nn.Functions;
import tensor.Tensor;

Tensor pred = new Tensor(new int[]{2}, new float[]{1f, 2f}, true);
Tensor target = new Tensor(new int[]{2}, new float[]{3f, 2f});

Tensor loss = Functions.mse_loss(pred, target);
loss.get(new int[]{0});      // 2.0   ((2² + 0²) / 2)
loss.backward();
pred.getGrad();              // [-2, 0]   2 * (pred - target) / n
```

## one_hot

```text
static Tensor one_hot(int size, int[] indexes, Device device, Boolean requires_grad)
```

A 1-D tensor of length `size` that is `1` at each position in `indexes` and `0` elsewhere. With one index it is a
one-hot vector; with several it is multi-hot; with none it is all zeros.

| Parameter | Description |
|---|---|
| `size` | Length of the vector (must be positive). |
| `indexes` | Positions to set to `1`, each in `[0, size)`. |
| `device` | Where to create it. |
| `requires_grad` | Whether it tracks gradients. |

**Throws** `IllegalArgumentException` if `size` is not positive, and `ArrayIndexOutOfBoundsException` if an index is out
of range (including negative).

```java
import nn.Functions;
import tensor.Device;

Functions.one_hot(4, new int[]{1}, Device.CPU, false);       // [0, 1, 0, 0]
Functions.one_hot(4, new int[]{0, 3}, Device.CPU, false);    // [1, 0, 0, 1]
```

## relu

```text
static Tensor relu(Tensor input)
```

Identical to [`TensorOps.relu`](Tensor-Operations#relu). Provided for symmetry with `torch.nn.functional.relu`.

See also: [Activation layers](nn-Activations), [Tensor Operations](Tensor-Operations).
