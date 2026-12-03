# Tensor

```text
class tensor.Tensor
```

A multi-dimensional array of `float` values that can record the operations applied to it so gradients can be
computed. This is the basic building block of the library.

A tensor has:

- a **shape** (`int[]`), for example `[2, 3]`;
- **strides**, which say how far apart elements are in memory (a fresh tensor is row-major / *contiguous*);
- **storage**, the buffer that holds the data, on a [device](Devices);
- a `requiresGrad` flag and, after `backward()`, a gradient tensor.

Every dimension must be positive. A tensor has at least one element.

## Constructors

```text
Tensor(int[] shape, float[] data, Device device, boolean requiresGrad)
Tensor(int[] shape, float[] data)                          // CPU, requiresGrad = false
Tensor(int[] shape, float[] data, Device device)           // requiresGrad = false
Tensor(int[] shape, float[] data, boolean requiresGrad)    // CPU
Tensor(float scalar)                                       // shape [1], CPU
```

| Parameter | Type | Description |
|---|---|---|
| `shape` | `int[]` | Size of each dimension. All entries must be greater than 0. The array is copied. |
| `data` | `float[]` | Values in row-major order. Its length must equal the product of `shape`. The array is copied. |
| `device` | `Device` | `Device.CPU` or `Device.CUDA`. Default `CPU`. |
| `requiresGrad` | `boolean` | Whether to track gradients for this tensor. Default `false`. |

**Throws** `IllegalArgumentException` if the length of `data` does not match the shape, or if any dimension is not
positive.

```java
import tensor.Device;
import tensor.Tensor;

Tensor t = new Tensor(new int[]{2, 3}, new float[]{1f, 2f, 3f, 4f, 5f, 6f});
Tensor g = new Tensor(new int[]{2}, new float[]{0.5f, 1.5f}, true);          // tracks gradients
Tensor s = new Tensor(7f);                                                   // shape [1]
```

## Factory methods

```text
static Tensor zeroes(int[] shape, Device device, boolean requiresGrad)
static Tensor ones(int[] shape, Device device, boolean requiresGrad)
static Tensor random(int[] shape, Device device, boolean requiresGrad)
```

| Method | Result |
|---|---|
| `zeroes` | All elements `0`. (The spelling is `zeroes`.) |
| `ones` | All elements `1`. |
| `random` | Samples from a standard normal distribution (mean 0, standard deviation 1). Not seedable. To seed or scale the values, build the data yourself and use the constructor. |

```java
import tensor.Device;
import tensor.Tensor;

Tensor weights = Tensor.random(new int[]{4, 3}, Device.CPU, true);
Tensor bias = Tensor.zeroes(new int[]{4, 1}, Device.CPU, true);
```

```text
static int flatDimension(int[] shape)
```

Returns the number of elements in a tensor of that shape (the product of the dimensions). Throws
`IllegalArgumentException` if any dimension is not positive.

## Reading and writing elements

```text
float get(int[] idx)
void  set(int[] idx, float val)
```

`idx` has one index per dimension. Element access goes through the strides, so it is correct for views such as the
result of `transpose()`. There is no bounds check on individual dimensions, so an index past the end of a dimension
reads the wrong element or throws `ArrayIndexOutOfBoundsException`.

```java
import tensor.Tensor;

Tensor t = new Tensor(new int[]{2, 3}, new float[]{1f, 2f, 3f, 4f, 5f, 6f});
t.get(new int[]{1, 0});        // 4.0
t.set(new int[]{1, 0}, 40f);
t.get(new int[]{1, 0});        // 40.0
```

For bulk access use the storage (see [Reading all the data](#reading-all-the-data)).

## Attributes

| Method | Returns |
|---|---|
| `int[] getShape()` | A copy of the shape. |
| `int[] getStrides()` | A copy of the strides. For shape `[2, 3]` they are `[3, 1]`. |
| `Device getDevice()` | The device that holds the data. |
| `boolean requiresGrad()` | Whether gradients are tracked. |
| `Tensor getGrad()` | The gradient, or `null` before any `backward()` has reached this tensor. Same shape as the tensor. |
| `Storage getStorage()` | The underlying buffer. See below. |
| `boolean isContiguous()` | `true` if the strides are those of a fresh row-major tensor. |
| `void setRequiresGrad(boolean)` | Turn gradient tracking on or off. |

## Reading all the data

`getStorage()` returns a `tensor.storage.Storage`:

| Method | Description |
|---|---|
| `int size()` | Number of floats in the buffer. |
| `Device device()` | The device the buffer lives on. |
| `float[] toHostArray()` | A **copy** of the whole buffer on the CPU, in storage order. |
| `void copyFromHost(float[] src)` | Overwrite the whole buffer. `src.length` must equal `size()`. |
| `float get(int i)`, `void set(int i, float v)` | Flat access by storage index. |

```java
import tensor.Tensor;

Tensor t = new Tensor(new int[]{2, 2}, new float[]{1f, 2f, 3f, 4f});
float[] values = t.getStorage().toHostArray();            // [1, 2, 3, 4]
t.getStorage().copyFromHost(new float[]{9f, 8f, 7f, 6f});
```

> `toHostArray()` returns storage order, not logical order. For a transposed view, call `contiguous()` first.

## Views: `transpose()` and `contiguous()`

```text
Tensor transpose()
Tensor contiguous()
```

`transpose()` **reverses the order of all dimensions** (for a matrix this is the usual transpose; for shape
`[2, 3, 4]` the result has shape `[4, 3, 2]`). It does not copy: the result shares storage with the original and only
the shape and strides change. Gradients flow back through it.

`contiguous()` returns the tensor itself if it is already contiguous, otherwise a new tensor with the same values laid
out in row-major order.

```java
import tensor.Tensor;

Tensor m = new Tensor(new int[]{2, 3}, new float[]{1f, 2f, 3f, 4f, 5f, 6f});
Tensor t = m.transpose();

t.getShape();            // [3, 2]
t.isContiguous();        // false
t.get(new int[]{2, 1});  // 6.0  (same as m.get(new int[]{1, 2}))

t.contiguous().getStorage().toHostArray();   // [1, 4, 2, 5, 3, 6]
```

Because a view shares storage, writing through one changes the other.

## Gradients

```text
void backward()
void backward(Tensor gradient)
void zeroGrad()
void addGrad(Tensor gradient)
void setBackward(Runnable backwardFunction, Tensor... parents)
```

Covered in [Autograd](Autograd). In short:

- `backward()` starts backpropagation from a **one-element** tensor with an initial gradient of `1`.
  It throws `IllegalStateException("Require an initial gradient.")` for larger tensors.
- `backward(gradient)` starts from any tensor, with the gradient you supply (same shape).
- `zeroGrad()` clears the gradients of this tensor and everything it was computed from.
- `addGrad` and `setBackward` are the hooks used to define new differentiable operations. Most users do not call
  them.

## Saving and loading

```text
void save(OutputStream out) throws IOException
void load(InputStream in) throws IOException
```

`save` writes the values as big-endian floats in row-major order, with **no shape information**. `load` reads
exactly as many floats as this tensor holds and stores them, so the tensor must already have the right shape. See
[Saving and Loading](Saving-and-Loading).

## Notes

- All arrays passed in (`shape`, `data`) and returned by `getShape()` and `getStrides()` are copies, so mutating them
  never changes the tensor. `getStorage()` is the exception: it exposes the real buffer.
- A tensor created with `requiresGrad = true` is a *leaf*. A tensor that is the result of an operation is not, and its
  gradient is recomputed on every `backward()`. See [Autograd](Autograd).
- Tensors do not implement `equals`, `hashCode` or `toString` in terms of their values. Compare with
  `getStorage().toHostArray()` and `Arrays.equals`.
- Two tensors in one operation must be on the same device. See [Devices](Devices).

See also: [Tensor Operations](Tensor-Operations), [Autograd](Autograd), [Devices](Devices).
