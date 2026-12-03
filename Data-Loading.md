# Data Loading

The `data` package serves random batches of examples as tensors.

```text
abstract class data.Dataloader
    class data.MNISTLoader extends Dataloader
    class data.CSVLoader   extends Dataloader
class data.Dataloader.Batch
class data.Utilities
```

A loader is created once, loads its dataset into memory, and then hands out batches with `getBatch(n)`.

## Dataloader

```text
int size()
abstract Batch getBatch(int batch_size)
```

| Method | Description |
|---|---|
| `size()` | Number of examples in the dataset. |
| `getBatch(n)` | A batch of `n` examples chosen **at random without repeats inside the batch**. Precondition: `1 <= n <= size()`. |

Batches are independent random draws: there is no epoch, so across calls the same example can come up again, and
nothing guarantees every example is seen exactly once. To visit the whole dataset, take `size() / n` batches per
"epoch", or call `getBatch(size())` for all examples in a random order.

### Batch

```text
Tensor getImages()
Tensor getLabels()
```

`Batch` holds the inputs (`getImages()`) and the targets (`getLabels()`) as tensors on the loader's device. They do
not require grad. The names say "images", but for non-image data (for example `CSVLoader`) they are just the inputs
and targets.

> `Batch`'s constructor is package-private, so a loader you write yourself has to live in the `data` package. Its
> `getBatch` can then return `new Batch(inputs, targets)`.

### Reproducibility

Every loader takes a `java.util.Random`. Pass `new Random(seed)` to get the same batch sequence on every run.

## MNISTLoader

```text
MNISTLoader(Path root, String mirror, boolean train, Device device, Random random) throws IOException
```

Loads the MNIST handwritten-digit dataset (60,000 training and 10,000 test images). Missing files are downloaded to
`root` once and reused afterwards.

| Parameter | Description |
|---|---|
| `root` | Folder to cache the dataset in, for example `Paths.get("data", "mnist")`. Created if missing. |
| `mirror` | URL prefix the four `.gz` files are downloaded from. A working value is `https://ossci-datasets.s3.amazonaws.com/mnist/`. It may also be a `file:` URL. |
| `train` | `true` for the training split (60,000 examples), `false` for the test split (10,000). |
| `device` | Device for the batch tensors. |
| `random` | Source of randomness for sampling. |

Constants: `MNISTLoader.ROWS = 28` and `MNISTLoader.COLS = 28`.

| Batch field | Shape | Values |
|---|---|---|
| `getImages()` | `[batch, 28, 28]` | pixels scaled to `[0, 1]` |
| `getLabels()` | `[batch]` | the digit, `0` to `9`, stored as a float |

**Throws** `IOException` if a file cannot be downloaded or read, a file has the wrong format, or the number of images
and labels differ.

```java
import data.Dataloader;
import data.MNISTLoader;
import tensor.Device;

import java.io.IOException;
import java.nio.file.Paths;
import java.util.Random;

static void mnist() throws IOException {
    MNISTLoader train = new MNISTLoader(
            Paths.get("data", "mnist"),
            "https://ossci-datasets.s3.amazonaws.com/mnist/",
            true, Device.CPU, new Random(42));

    train.size();                                    // 60000

    Dataloader.Batch batch = train.getBatch(32);
    batch.getImages().getShape();                    // [32, 28, 28]
    batch.getLabels().getShape();                    // [32]
}
```

The images arrive as `[batch, 28, 28]`, but `Linear` wants a `[784, 1]` column per image. Copy each image's 784 values
into a column tensor:

```java
import data.Dataloader;
import tensor.Device;
import tensor.Tensor;

import java.util.Arrays;

static Tensor imageColumn(Dataloader.Batch batch, int i) {
    float[] all = batch.getImages().getStorage().toHostArray();     // batch * 784 floats
    return new Tensor(new int[]{784, 1}, Arrays.copyOfRange(all, i * 784, (i + 1) * 784), Device.CPU);
}
```

The [MNIST tutorial](Tutorial-MNIST) uses this in a full training loop.

## CSVLoader

```text
CSVLoader(Path data_path, Path label_path, int[] dataShape, int[] labelShape,
          Device device, Random random) throws IOException
```

Loads inputs and targets from two comma-separated files whose rows line up one-to-one.

| Parameter | Description |
|---|---|
| `data_path` | CSV with one example per row. |
| `label_path` | CSV with the matching target for each row. |
| `dataShape` | Shape of **one** input. Its product must be the number of values to read from each data row. |
| `labelShape` | Shape of **one** target, likewise. |
| `device`, `random` | As above. |

CSV rules: comma separated floats, **no header row**, one example per line, and no blank lines. A cell that is not a
number throws `NumberFormatException`. A row may hold more values than the shape needs (the extra values are
ignored), but not fewer.

| Batch field | Shape |
|---|---|
| `getImages()` | `[batch, ...dataShape]` |
| `getLabels()` | `[batch, ...labelShape]` |

`size()` is the number of rows in the label file. The two files should have the same number of rows.

```java
import data.CSVLoader;
import data.Dataloader;
import tensor.Device;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;

static void csv() throws IOException {
    // three examples with two features each, and one target each
    Files.writeString(Path.of("x.csv"), "0.1,0.2\n0.3,0.4\n0.5,0.6\n");
    Files.writeString(Path.of("y.csv"), "0\n1\n0\n");

    CSVLoader loader = new CSVLoader(Path.of("x.csv"), Path.of("y.csv"),
            new int[]{2}, new int[]{1}, Device.CPU, new Random(1));

    Dataloader.Batch batch = loader.getBatch(2);
    batch.getImages().getShape();    // [2, 2]
    batch.getLabels().getShape();    // [2, 1]
}
```

## Utilities

`data.Utilities` holds the helpers the loaders are built from. They are `public static` and useful for writing your
own loader.

| Method | Description |
|---|---|
| `Path fetch(Path root, String mirror, String resource)` | Returns `root/resource`, downloading `mirror + resource` first if the file is missing. |
| `void download(String url, Path path)` | Downloads `url` to `path` through a temporary `.part` file, so an interrupted download is never mistaken for a finished one. |
| `DataInputStream openGzip(Path path)` | Opens a gzip file as a buffered data stream. |
| `byte[] readGzipImages(Path path, int rows, int cols)` | Reads a gzipped IDX image file into one byte per pixel. Checks the magic number (2051) and the image size. |
| `byte[] readGzipLabels(Path path)` | Reads a gzipped IDX label file, one byte per label. Checks the magic number (2049). |
| `List<float[]> readCSVtoArray(Path path)` | Parses a CSV into one `float[]` per line. |
| `int[] range(int size)` | `[0, 1, ..., size - 1]`. |
| `void partialShuffle(int[] indices, int count, Random random)` | Partial Fisher-Yates shuffle: afterwards the first `count` entries are a uniform random sample without repeats. |

All of the I/O methods throw `IOException`.

## Notes

- The whole dataset is held in memory.
- A loader is **not thread safe**. It keeps a shared index array and a `Random`.
- Pixels are stored as bytes inside `MNISTLoader` and converted to floats per batch, so memory use is about 47 MB for
  the training set.

See also: [Tutorial: Training an MNIST Classifier](Tutorial-MNIST), [Tensor](Tensor).
