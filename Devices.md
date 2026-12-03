# Devices

```text
enum tensor.Device { CUDA, CPU }
```

Every tensor lives on a device, and every operation runs on the device of its inputs.

| Device | Where the data lives | Needs |
|---|---|---|
| `Device.CPU` | Java heap (`float[]`) | nothing |
| `Device.CUDA` | GPU memory, GPU 0 | NVIDIA GPU, driver, and the PTX kernels (see below) |

The device is chosen when a tensor is created and cannot be changed afterwards:

```java
import tensor.Device;
import tensor.Tensor;

Tensor cpu = new Tensor(new int[]{2}, new float[]{1f, 2f});                          // CPU by default
Tensor gpu = new Tensor(new int[]{2}, new float[]{1f, 2f}, Device.CUDA);

cpu.getDevice();   // CPU
```

`nn` layers take a device in their constructors ([`Linear`](nn-Linear), [`Embedding`](nn-Embedding)), and the data
loaders take one too ([Data Loading](Data-Loading)), so a model and its batches can be created on the same device.

## Mixing devices

All tensors in one operation must be on the same device. Mixing them throws a `RuntimeException` with the message
`Devices do not match.` There is no `to(device)` method. To move a tensor, copy its values into a new tensor on the
target device:

```java
import tensor.Device;
import tensor.Tensor;

Tensor onCpu = new Tensor(new int[]{2, 2}, new float[]{1f, 2f, 3f, 4f});

Tensor onGpu = new Tensor(onCpu.getShape(),
        onCpu.contiguous().getStorage().toHostArray(),   // values in row-major order
        Device.CUDA,
        onCpu.requiresGrad());
```

The copy is a **new leaf tensor** with no autograd history connecting it to the original.

## CPU

The CPU backend is written in plain Java. Large element-wise operations and matrix multiplications are split across a
thread pool with one thread per available processor. Small tensors (under about 32,768 elements) run on the calling
thread.

## CUDA

All operations in [`TensorOps`](Tensor-Operations) have CUDA implementations, as do the `nn` layers built on them.

### Requirements

- An NVIDIA GPU with a working driver. torontorch uses the **CUDA Driver API** through
  [JCuda](http://www.jcuda.org/) 12.6.0 and always selects device `0`.
- The JCuda native libraries. The build pulls in `jcuda-natives` with the classifier `linux-x86_64`, or
  `windows-x86_64` when built on Windows. There is no macOS build of the natives, so macOS is CPU-only.
- The compiled PTX kernels, `elementwise.ptx` and `matmul.ptx`.

### Kernel files

The CUDA backend loads its kernels from these **relative paths**:

```text
src/main/resources/ptx/elementwise.ptx
src/main/resources/ptx/matmul.ptx
```

So a program that uses `Device.CUDA` must run with a working directory that contains that folder, for example the
root of a torontorch checkout. The kernels are compiled from `kernels/elementwise.cu` and `kernels/matmul.cu` with
`compile_kernels.sh`, which calls `nvcc -ptx -arch=compute_86` (NVIDIA Ampere, for example the RTX 30 series and
A4000). For another GPU generation, change the `-arch` value in the script and recompile.

If the kernels or the GPU are missing, the first CUDA tensor you create fails with a JCuda error such as
`UnsatisfiedLinkError`, `CudaException`, or `NoClassDefFoundError` when the JCuda jars are absent. Code that only uses
`Device.CPU` is not affected.

### Behaviour on the GPU

- The CUDA context is created lazily, the first time a CUDA tensor is allocated.
- CUDA tensors start zero-filled. `toHostArray()` copies the data back to the CPU.
- Operations synchronise before returning, so results are ready when a call completes.

## Backends (advanced)

Each device has a backend object that implements the actual math. You normally never touch it, because
[`TensorOps`](Tensor-Operations) picks the right one. It is exposed for tools that need an operation `TensorOps` does
not wrap.

```text
tensor.backend.BackendFactory.backendFor(Device device) -> TensorBackend
```

`TensorBackend` is an interface; the same instance is returned for the same device.

| Method | Description |
|---|---|
| `matmul`, `add`, `subtract`, `multiply`, `divide` | Same results as the `TensorOps` versions, without autograd. |
| `exp`, `log`, `relu`, `negate` | Element-wise, without autograd. |
| `reluBackward(a, gradOut)` | `gradOut` where `a > 0`, else 0. |
| `mean(a)`, `meanBackward(a, gradOut)` | Mean of all elements; its gradient. |
| `dot(a, b)` | Inner product as a `[1]` tensor. |
| `broadcast(shape, a)` | Fill `shape` with the one value in `a`. |
| `double sum(a)` | Sum of all elements as a plain `double`. |
| `void fill_(a, value)` | Set every element of `a` to `value`, in place. |
| `void add_(a, b)`, `void subtract_(a, b)` | In place, with **no** `requiresGrad` check. |

Backend methods **do not record autograd history**, which makes them handy for optimizer updates:

```java
import tensor.Device;
import tensor.Tensor;
import tensor.backend.BackendFactory;
import tensor.backend.TensorBackend;

TensorBackend backend = BackendFactory.backendFor(Device.CPU);

Tensor w = new Tensor(new int[]{2}, new float[]{1f, 2f}, true);
Tensor g = new Tensor(new int[]{2}, new float[]{0.5f, 0.5f});

backend.subtract_(w, g);                 // w -= g, allowed even though w requires grad
backend.sum(w);                          // 2.0 (a double)
backend.fill_(g, 0f);                    // g is now all zeros
```

See [`SinTrainingDemo`](Examples#sintrainingdemo) for a model trained entirely with backend updates.
