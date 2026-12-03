# Saving and Loading

You can save a single tensor to any `OutputStream`, or a whole model to a file. Loading writes the stored values
**into an existing tensor or module**, so you create the object first with the right shape and then fill it.

| What | Save | Load |
|---|---|---|
| One tensor, to a stream | `tensor.save(OutputStream)` | `tensor.load(InputStream)` |
| A whole model, to a file | `module.toFile(String path)` | `module.fromFile(String path)` |

All four throw `IOException`.

## Models

```java
import nn.Linear;
import nn.Module;
import nn.ReLU;
import nn.Sequential;
import tensor.Device;

import java.io.IOException;

static Module build() {
    return new Sequential(new Module[]{
            new Linear(784, 128, Device.CPU),
            new ReLU(),
            new Linear(128, 10, Device.CPU)});
}

static void roundTrip() throws IOException {
    Module trained = build();
    // ... train it ...
    trained.toFile("model.bin");

    Module restored = build();            // same architecture, fresh random weights
    restored.fromFile("model.bin");       // now identical to `trained`
}
```

Rules:

- `fromFile` needs a module with **exactly the same architecture** (same layers, sizes and order) as the one that was
  saved. The file does not describe the architecture, so build the model with the same code both times.
- `toFile` replaces an existing file. `fromFile` throws `FileNotFoundException` (an `IOException`) if the file does not
  exist and `EOFException` if the file holds fewer values than the model needs.
- Loading does not check for **extra** data at the end of the file, so a file from a larger model loads silently into
  a smaller one if the leading parameters happen to fit. Keep the model code and file together.
- Only parameter values are stored. Gradients are not, and `requiresGrad` flags are whatever the freshly built model
  already has.

## Single tensors

```java
import tensor.Device;
import tensor.Tensor;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;

static void saveAndLoad() throws IOException {
    Tensor t = new Tensor(new int[]{2, 3}, new float[]{1f, 2f, 3f, 4f, 5f, 6f});

    try (OutputStream out = Files.newOutputStream(Path.of("t.bin"))) {
        t.save(out);
    }

    Tensor restored = Tensor.zeroes(new int[]{2, 3}, Device.CPU, false);   // shape must match
    try (InputStream in = Files.newInputStream(Path.of("t.bin"))) {
        restored.load(in);
    }
}
```

`save` and `load` do **not** close the stream, so you can put several tensors in one stream and read them back in the
same order:

```java
import tensor.Device;
import tensor.Tensor;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

static void several(Tensor a, Tensor b) throws IOException {
    try (var out = new BufferedOutputStream(Files.newOutputStream(Path.of("two.bin")))) {
        a.save(out);
        b.save(out);
    }

    Tensor a2 = Tensor.zeroes(a.getShape(), Device.CPU, false);
    Tensor b2 = Tensor.zeroes(b.getShape(), Device.CPU, false);
    try (var in = new BufferedInputStream(Files.newInputStream(Path.of("two.bin")))) {
        a2.load(in);
        b2.load(in);
    }
}
```

Wrap file streams in `BufferedOutputStream` and `BufferedInputStream`: values are written one at a time and the
unbuffered form is slow for large tensors.

## File format

The format is intentionally minimal:

```text
for each tensor, in order:
    one 32-bit IEEE-754 float per element, big-endian, row-major (C order)
```

- **No header, no shape, no names.** A tensor with `n` elements takes exactly `4 * n` bytes. A model file is the
  concatenation of its `parameters()` in order, so its size is `4 *` the total parameter count.
- Views are saved in **logical** order: `save` calls `contiguous()` first, so a transposed tensor is written as the
  transpose.
- `load` writes values straight into the tensor's storage in the order they were read. Load into a contiguous tensor.
  Loading into a view such as a transposed tensor does not follow its strides.
- Works for CPU and CUDA tensors alike. CUDA data is copied to the host to save and back to the device to load.

Reading a model file from another language is straightforward. In Python with NumPy:

```text
import numpy as np
values = np.fromfile("model.bin", dtype=">f4")       # big-endian float32
```

You then split `values` according to the layer shapes, in `parameters()` order (for `Linear` that is the
`[out, in]` weights followed by the `[out, 1]` bias).

See also: [nn.Module](nn-Module), [Tensor](Tensor).
