# Tensor Operations

```text
class tensor.TensorOps
```

All tensor math is exposed as `static` methods on `TensorOps`. Each operation:

- returns a **new tensor** and leaves its inputs unchanged (except the explicitly in-place `add_` and `subtract_`);
- runs on the device of its inputs, which must all be on the **same device**;
- records how to compute gradients if any input has `requiresGrad = true`, in which case the result also has
  `requiresGrad = true` (see [Autograd](Autograd)).

There is **no broadcasting**. Binary element-wise operations require equal shapes. To combine a tensor with a scalar,
expand the scalar first with [`broadcast`](#broadcast).

## Summary

| Function | Inputs | Output shape | Notes |
|---|---|---|---|
| [`add(a, b)`](#add-subtract-multiply-divide) | same shape | same shape | `a + b` |
| [`subtract(a, b)`](#add-subtract-multiply-divide) | same shape | same shape | `a - b` |
| [`multiply(a, b)`](#add-subtract-multiply-divide) | same shape | same shape | element-wise `a * b` |
| [`divide(a, b)`](#add-subtract-multiply-divide) | same shape | same shape | `a / b`; dividing by `0` gives `Infinity` or `NaN` |
| [`matmul(a, b)`](#matmul) | `[M, K]`, `[K, N]` | `[M, N]` | matrix product, 2-D only |
| [`dot(a, b)`](#dot) | same shape | `[1]` | sum of element-wise products |
| [`exp(a)`](#exp-and-log) | any | same | `e^a` |
| [`log(a)`](#exp-and-log) | any | same | natural log; `log(0) = -Infinity`, negative gives `NaN` |
| [`relu(a)`](#relu) | any | same | `max(0, a)` |
| [`mean(a)`](#mean) | any | `[1]` | mean of all elements |
| [`broadcast(shape, a)`](#broadcast) | one element | `shape` | fill a tensor with one value |
| [`add_(a, b)`](#in-place-operations) | same shape | (modifies `a`) | in place |
| [`subtract_(a, b)`](#in-place-operations) | same shape | (modifies `a`) | in place |

## add, subtract, multiply, divide

```text
static Tensor add(Tensor a, Tensor b)
static Tensor subtract(Tensor a, Tensor b)
static Tensor multiply(Tensor a, Tensor b)
static Tensor divide(Tensor a, Tensor b)
```

Element-wise arithmetic.

**Throws**
- `IllegalArgumentException("Tensor shapes do not match.")` if the shapes differ.
- A `RuntimeException` ("Devices do not match.") if the tensors are on different devices.

```java
import tensor.Tensor;
import tensor.TensorOps;

Tensor a = new Tensor(new int[]{3}, new float[]{4f, 9f, 16f});
Tensor b = new Tensor(new int[]{3}, new float[]{2f, 3f, 4f});

TensorOps.add(a, b);        // [6, 12, 20]
TensorOps.subtract(a, b);   // [2, 6, 12]
TensorOps.multiply(a, b);   // [8, 27, 64]
TensorOps.divide(a, b);     // [2, 3, 4]
```

**Gradients** (with upstream gradient `g`):

| Op | `grad a` | `grad b` |
|---|---|---|
| `add` | `g` | `g` |
| `subtract` | `g` | `-g` |
| `multiply` | `g * b` | `g * a` |
| `divide` | `g / b` | `-g * a / b²` |

## matmul

```text
static Tensor matmul(Tensor a, Tensor b)
```

Matrix product of a `[M, K]` tensor and a `[K, N]` tensor, giving `[M, N]`.

- Both inputs must be **2-D**. There is no batched matmul, and no vector form. Use a `[K, 1]` column to multiply by a
  vector (this is what [`nn.Linear`](nn-Linear) does).
- Transposed views are accepted without copying.

**Throws** `IllegalArgumentException("Shape Mismatch")` if either input is not 2-D or the inner dimensions differ.

```java
import tensor.Tensor;
import tensor.TensorOps;

Tensor a = new Tensor(new int[]{2, 3}, new float[]{1f, 2f, 3f, 4f, 5f, 6f});

TensorOps.matmul(a, a.transpose());   // [2, 2]: [[14, 32], [32, 77]]

Tensor v = new Tensor(new int[]{3, 1}, new float[]{1f, 0f, -1f});
TensorOps.matmul(a, v);               // [2, 1]: [[-2], [-2]]
```

**Gradients:** `grad a = g · bᵀ`, `grad b = aᵀ · g`.

## dot

```text
static Tensor dot(Tensor a, Tensor b)
```

Sum of the element-wise products of two tensors of the same shape (any number of dimensions). The result has shape
`[1]`, not a bare float.

```java
import tensor.Tensor;
import tensor.TensorOps;

Tensor a = new Tensor(new int[]{3}, new float[]{1f, 2f, 3f});
Tensor b = new Tensor(new int[]{3}, new float[]{4f, 5f, 6f});

TensorOps.dot(a, b);                       // [32]
TensorOps.dot(a, b).get(new int[]{0});     // 32.0
```

`dot(a, ones)` is a convenient way to sum all elements of `a`.

**Gradients:** `grad a = g * b` and `grad b = g * a`, where `g` is the scalar upstream gradient.

## exp and log

```text
static Tensor exp(Tensor a)
static Tensor log(Tensor a)
```

Element-wise `e^x` and natural logarithm.

```java
import tensor.Tensor;
import tensor.TensorOps;

Tensor x = new Tensor(new int[]{2}, new float[]{0f, 1f});
TensorOps.exp(x);                                        // [1, 2.7182817]
TensorOps.log(new Tensor(new int[]{2}, new float[]{1f, 0f}));   // [0, -Infinity]
```

`exp` overflows to `Infinity` for inputs above about `88.7` in `float`. For probabilities prefer the numerically stable
[`nn.Functions.softmax`](nn-Functions) and `log_softmax` over writing `exp` and `log` yourself.

**Gradients:** `exp`: `g * exp(a)`. `log`: `g / a`.

## relu

```text
static Tensor relu(Tensor a)
```

`max(0, a)` element-wise. The gradient is `g` where `a > 0` and `0` elsewhere (including at exactly `0`).

```java
import tensor.Tensor;
import tensor.TensorOps;

TensorOps.relu(new Tensor(new int[]{4}, new float[]{-2f, 0f, 1f, 3f}));   // [0, 0, 1, 3]
```

## mean

```text
static Tensor mean(Tensor a)
```

The mean of **all** elements, as a tensor of shape `[1]`. There is no per-axis reduction. The gradient spreads the
upstream gradient evenly: `g / n` for each of the `n` elements.

```java
import tensor.Tensor;
import tensor.TensorOps;

Tensor m = new Tensor(new int[]{2, 3}, new float[]{1f, 2f, 3f, 4f, 5f, 6f});
TensorOps.mean(m);   // [3.5]
```

## broadcast

```text
static Tensor broadcast(int[] shape, Tensor a)
```

Returns a tensor of the given `shape` in which every element equals the single value in `a`.

| Parameter | Description |
|---|---|
| `shape` | The shape of the result. |
| `a` | A tensor with exactly **one element**. |

**Throws** `IllegalStateException` if `a` has more than one element.

This is the way to combine a scalar with a tensor, since `add`, `multiply` and friends need equal shapes:

```java
import tensor.Tensor;
import tensor.TensorOps;

Tensor x = new Tensor(new int[]{3}, new float[]{1f, 2f, 3f});
Tensor two = TensorOps.broadcast(x.getShape(), new Tensor(2f));

TensorOps.multiply(x, two);   // [2, 4, 6]
```

**Gradient:** the upstream gradient summed over all elements, delivered to `a`.

## In-place operations

```text
static void add_(Tensor a, Tensor b)         // a += b
static void subtract_(Tensor a, Tensor b)    // a -= b
```

Modify `a` directly, returning nothing. The trailing underscore marks an in-place operation, as in PyTorch.

**Throws**
- `IllegalStateException("In-place operations are not supported during autograd.")` if **either** tensor has
  `requiresGrad = true`.
- `IllegalArgumentException` if the shapes differ.

```java
import tensor.Tensor;
import tensor.TensorOps;

Tensor a = new Tensor(new int[]{2}, new float[]{1f, 2f});
TensorOps.add_(a, new Tensor(new int[]{2}, new float[]{10f, 10f}));   // a is now [11, 12]
```

Because of the `requiresGrad` restriction you cannot use these to update model parameters. See
[Updating parameters](Autograd#updating-parameters) for the supported pattern.

## Errors at a glance

| Situation | Exception |
|---|---|
| Different shapes in `add`, `subtract`, `multiply`, `divide`, `dot`, `add_`, `subtract_` | `IllegalArgumentException` |
| Non-2-D input or mismatched inner dimension in `matmul` | `IllegalArgumentException("Shape Mismatch")` |
| Tensors on different devices | `RuntimeException("Devices do not match.")` |
| `broadcast` of a tensor with more than one element | `IllegalStateException` |
| `add_` / `subtract_` with a tensor that requires grad | `IllegalStateException` |

See also: [Tensor](Tensor), [Autograd](Autograd), [nn.Functions](nn-Functions).
