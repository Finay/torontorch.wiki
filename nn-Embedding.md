# nn.Embedding

```text
class nn.Embedding extends nn.Module

Embedding(int num_embeddings, int embedding_dim, Device device)
```

A table of learnable vectors. Each of `num_embeddings` items has an `embedding_dim`-dimensional vector, stored as a
column of the table.

## Parameters

| Name | Type | Description |
|---|---|---|
| `num_embeddings` | `int` | Number of items (vocabulary size). |
| `embedding_dim` | `int` | Length of each vector. |
| `device` | `Device` | Where the table is created. |

## Shapes

| Tensor | Shape |
|---|---|
| table (`parameters().get(0)`) | `[embedding_dim, num_embeddings]` |
| input | `[num_embeddings, k]`, one **one-hot column** per item to look up |
| output | `[embedding_dim, k]` |

`forward(input)` is the matrix product `table × input`. A one-hot column therefore selects one column of the table, and
a column with several non-zero entries returns their weighted sum. It does **not** take integer indices the way
PyTorch's `nn.Embedding` does.

## Initialization

The table is drawn from a standard normal distribution (mean 0, standard deviation 1) and requires grad. It cannot be
seeded through the constructor. To make it reproducible, overwrite it:

```java
import nn.Embedding;
import tensor.Device;

import java.util.Random;

Embedding emb = new Embedding(5, 3, Device.CPU);
Random random = new Random(1);
float[] values = new float[5 * 3];
for (int i = 0; i < values.length; i++) {
    values[i] = (float) random.nextGaussian() * 0.1f;
}
emb.parameters().get(0).getStorage().copyFromHost(values);
```

## Example

```java
import nn.Embedding;
import tensor.Device;
import tensor.Tensor;

Embedding emb = new Embedding(5, 3, Device.CPU);      // 5 items, 3-dimensional vectors

float[] item = new float[5];
item[3] = 1f;                                         // look up item 3
Tensor vector = emb.forward(new Tensor(new int[]{5, 1}, item));

vector.getShape();                                    // [3, 1]  (column 3 of the table)
```

Several items at once, one column each:

```java
import nn.Embedding;
import tensor.Device;
import tensor.Tensor;

Embedding emb = new Embedding(4, 2, Device.CPU);

// columns select items 3 and 0
Tensor batch = new Tensor(new int[]{4, 2}, new float[]{
        0f, 1f,
        0f, 0f,
        0f, 0f,
        1f, 0f});

Tensor out = emb.forward(batch);                      // [2, 2]
```

Gradients only reach the columns that were selected, so unused items are not changed by an update.

See also: [nn.Module](nn-Module), [nn.Linear](nn-Linear).
