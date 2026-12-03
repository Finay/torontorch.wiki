# nn.Sequential

```text
class nn.Sequential extends nn.Module

Sequential(Module[] modules)
```

A container that applies its modules one after another. The output of each module is the input of the next.

## Parameters

| Name | Type | Description |
|---|---|---|
| `modules` | `Module[]` | The layers, in the order they are applied. |

The constructor takes an **array**, not varargs: write `new Sequential(new Module[]{ ... })`.

## Behaviour

- `forward(input)` calls `forward` on each module in turn and returns the last result.
- `parameters()` returns the parameters of all modules, concatenated in module order (so the weights of the first
  layer come first). Modules with no parameters, such as `ReLU`, contribute nothing.
- `toFile` and `fromFile` (inherited from [`Module`](nn-Module)) save and load all those parameters in that order.
- A `Sequential` with no modules returns its input unchanged and has no parameters.
- A `Sequential` is itself a `Module`, so they can be nested.

## Example

A small classifier for 784-pixel inputs and 10 classes:

```java
import nn.Linear;
import nn.Module;
import nn.ReLU;
import nn.Sequential;
import tensor.Device;
import tensor.Tensor;

import java.util.Random;

Random random = new Random(0);
Module model = new Sequential(new Module[]{
        new Linear(784, 128, Device.CPU, random),
        new ReLU(),
        new Linear(128, 10, Device.CPU, random)
});

Tensor image = Tensor.zeroes(new int[]{784, 1}, Device.CPU, false);
Tensor logits = model.forward(image);       // [10, 1]

model.parameters().size();                  // 4: weights and bias of each Linear
```

Passing the same `Random` to every layer keeps the whole model reproducible from one seed.

## Nesting

```java
import nn.Linear;
import nn.Module;
import nn.ReLU;
import nn.Sequential;
import tensor.Device;

Module block = new Sequential(new Module[]{new Linear(8, 8, Device.CPU), new ReLU()});
Module net = new Sequential(new Module[]{
        block,
        block,                                  // the same instance twice shares its weights
        new Linear(8, 2, Device.CPU)
});
```

Using one instance twice shares its weights, and its parameters then appear twice in `parameters()`. Create separate
instances if you want separate weights. (Saving such a model writes the shared weights twice, and loading restores
them consistently.)

## Limits

There are no named children and no indexing: a `Sequential` does not expose its modules. Keep your own references to
the layers you need to inspect.

See also: [nn.Module](nn-Module), [nn.Linear](nn-Linear), [Activation layers](nn-Activations).
