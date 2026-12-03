# Troubleshooting

Common errors and what they mean. Messages are quoted from the library.

## Shape errors

| Message | Typical cause and fix |
|---|---|
| `Tensor shapes do not match.` | A binary operation (`add`, `subtract`, `multiply`, `divide`, `dot`) got tensors of different shapes. There is no broadcasting: make the shapes equal, or expand a scalar with `TensorOps.broadcast`. A common case is a `Linear` layer given a matrix with more than one column. Feed it one `[in, 1]` column at a time. |
| `Shape Mismatch` | `matmul` needs two 2-D tensors with matching inner dimensions (`[M, K]` and `[K, N]`). A 1-D tensor such as `[784]` is rejected. Use a column `[784, 1]`. |
| `Shape and Data mismatch : (shape flat dim) 4!= 3 data length` | The `float[]` passed to the `Tensor` constructor has a different length than the product of the shape. |
| `Shape cannot contain non-positive values.` | A dimension was `0` or negative. Tensors cannot be empty. |
| `Gradient shape mismatch.` | `backward(gradient)` or a custom `addGrad` got a gradient whose shape differs from the tensor's. |
| `Shape Mistmatch` | An in-place op (`add_`, `subtract_`) got different shapes. (The misspelling is in the message.) |

## Autograd errors

| Message | Cause and fix |
|---|---|
| `Require an initial gradient.` | `backward()` was called on a tensor with more than one element. Reduce it first (`TensorOps.mean`, or `dot` with a tensor of ones), or call `backward(gradient)`. |
| `In-place operations are not supported during autograd.` | `TensorOps.add_` or `subtract_` was used on a tensor that requires grad. Update parameters by computing the new values with ordinary ops and writing them into `getStorage().copyFromHost(...)`. See [Autograd](Autograd#updating-parameters). |
| `Broadcasting tensor must be scalar :(` | `TensorOps.broadcast` was given a tensor with more than one element. |
| `getGrad()` is `null` | No backward pass has reached that tensor yet, or it does not require grad. |
| Gradients are larger than expected | Leaf gradients **accumulate**. Call `zeroGrad()` after each update. |
| Gradients are all zero for one layer | A `ReLU` may be zero for every input (a "dead" layer), or the layer was not part of the expression you called `backward()` on. |

## Training problems

| Symptom | Likely cause |
|---|---|
| Loss is `NaN` from the first step | Check the inputs for `NaN` or `Infinity`. `cross_entropy_loss` is stable for large logits, but your own `exp`/`log` code may not be. Prefer `Functions.softmax` and `log_softmax`. |
| Loss grows each step | The learning rate is too high. Try a value 10 times smaller. |
| Loss never changes | Parameters were not updated. Make sure you copy the update into the parameter's storage, and that you pass `model.parameters()` (not copies). |
| Accuracy stuck at about 10% on MNIST | The same as above, or the loss was fed the output of `Softmax` instead of raw scores. |
| `cross_entropy_loss` throws a shape error | `target` must have the same shape as the logits. For `[10, 1]` logits build a `[10, 1]` target. `Functions.one_hot` returns a 1-D tensor. |
| Different results on every run | `Tensor.random` and `Embedding` are not seedable. Use `new Linear(in, out, device, new Random(seed))` and pass seeded `Random`s to loaders. |

## Devices and CUDA

| Message or symptom | Cause and fix |
|---|---|
| `Devices do not match.` | Two tensors in one operation are on different devices. There is no `to(device)`: create the tensor on the right device, or copy its values into a new one. See [Devices](Devices#mixing-devices). |
| `NoClassDefFoundError: jcuda/driver/JCudaDriver` | You created a `Device.CUDA` tensor without the JCuda libraries on the classpath. Use Maven so the dependencies come along, or stay on `Device.CPU`. |
| `UnsatisfiedLinkError` or a `CudaException` | No NVIDIA driver or no native JCuda library for your platform. CUDA is supported on Linux and Windows x86-64 only. |
| A `CudaException` such as `CUDA_ERROR_FILE_NOT_FOUND` when the first operation runs | The kernels cannot be found. The program must run from a folder that contains `src/main/resources/ptx/*.ptx`. See [Devices](Devices#kernel-files). |

## Data loading

| Message | Cause and fix |
|---|---|
| `java.net.UnknownHostException` or `IOException` while creating `MNISTLoader` | The dataset could not be downloaded. Check the network or the `mirror` URL, or place the four `.gz` files in the `root` folder by hand. |
| `Bad magic number in ...` | A downloaded file is not a valid MNIST file (for example an HTML error page was saved). Delete it and retry. |
| `Image and label counts do not match` | The image and label files are from different splits or are corrupt. |
| `NumberFormatException` in `CSVLoader` | A cell is not a number, there is a header row, or there is a blank line. CSVs must hold only numbers. |
| `ArrayIndexOutOfBoundsException` from `CSVLoader.getBatch` | A CSV row has fewer values than the shape needs. |
| `IllegalArgumentException: bound must be positive` from `getBatch` | The batch size is larger than the dataset. Keep `1 <= batch size <= size()`. A batch size of `0` or less also fails (`IllegalArgumentException` or `NegativeArraySizeException`). |
| A custom loader will not compile | `Dataloader.Batch`'s constructor is package-private. Put your loader in the `data` package. |

## Saving and loading

| Message | Cause and fix |
|---|---|
| `EOFException` from `fromFile` | The file is shorter than the model needs, usually because the architecture differs from the one that was saved. |
| Loads without error but results are wrong | The architecture has the same total size but a different layout, so the values landed in the wrong places. The file stores no shapes, so build the model with the same code. |
| `FileNotFoundException` | The path is wrong. Relative paths are resolved against the working directory of the JVM. |

## Build and install

| Message | Cause and fix |
|---|---|
| `status code: 401` | The token is missing or lacks `read:packages`. See [Installation](Installation#1-get-a-token). |
| `status code: 404` | That version is not published. Check <https://github.com/Finay/torontorch/releases>. |
| `reference to Module is ambiguous` | `import nn.*;` matches `java.lang.Module` too. Write `import nn.Module;`. |

## Still stuck?

Open an issue at <https://github.com/Finay/torontorch/issues> with the code that fails, the full stack trace, and your
Java and OS versions.
