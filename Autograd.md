# Autograd

torontorch computes gradients by **reverse-mode automatic differentiation**. Every operation in
[`TensorOps`](Tensor-Operations) remembers its inputs and how to send a gradient back to them. Calling `backward()` on
a result walks that record in reverse and fills in the gradients.

## The basics

```java
import tensor.Tensor;
import tensor.TensorOps;

Tensor x = new Tensor(new int[]{3}, new float[]{1f, 2f, 3f}, true);   // requiresGrad = true
Tensor w = new Tensor(new int[]{3}, new float[]{4f, 5f, 6f}, true);

Tensor loss = TensorOps.dot(x, w);   // shape [1]
loss.backward();

x.getGrad();   // [4, 5, 6]
w.getGrad();   // [1, 2, 3]
```

1. **Mark tensors that need gradients** with `requiresGrad = true`, in the constructor or factory, or later with
   `setRequiresGrad(true)`.
2. **Compute** a result with `TensorOps` (or an `nn` layer). If any input requires grad, so does the result.
3. **Call `backward()`** on a result with exactly one element.
4. **Read `getGrad()`** on the tensors you created. Before any backward pass it is `null`.

Tensors that do not require grad are skipped: `getGrad()` stays `null` for them.

## backward

```text
void backward()
void backward(Tensor gradient)
```

- `backward()` is for a **one-element** tensor (a loss). It starts with a gradient of `1`. On any larger tensor it
  throws `IllegalStateException("Require an initial gradient.")`.
- `backward(gradient)` works for a tensor of any shape. `gradient` must have the **same shape** as the tensor and is
  the gradient of some downstream scalar with respect to it. Use it to start from a vector output:

```java
import tensor.Tensor;
import tensor.TensorOps;

Tensor a = new Tensor(new int[]{3}, new float[]{1f, 2f, 3f}, true);
Tensor b = new Tensor(new int[]{3}, new float[]{10f, 20f, 30f}, true);

Tensor sum = TensorOps.add(a, b);                       // shape [3]
sum.backward(new Tensor(new int[]{3}, new float[]{1f, 0.5f, 0f}));

a.getGrad();   // [1, 0.5, 0]
b.getGrad();   // [1, 0.5, 0]
```

## Leaf tensors and accumulation

A **leaf** is a tensor you created directly (a weight, an input). A **non-leaf** is the result of an operation.

| | Leaf | Non-leaf |
|---|---|---|
| Created by | constructor / factory | a `TensorOps` call or `nn` layer |
| Gradient on each `backward()` | **added to** what is already there | **reset**, then recomputed |

This is the same behaviour as PyTorch: gradients accumulate on leaves, so you must clear them between steps.

```java
import tensor.Tensor;
import tensor.TensorOps;

Tensor x = new Tensor(new int[]{2}, new float[]{1f, 1f}, true);
Tensor c = new Tensor(new int[]{2}, new float[]{3f, 4f});

TensorOps.dot(x, c).backward();
x.getGrad();   // [3, 4]

TensorOps.dot(x, c).backward();
x.getGrad();   // [6, 8]   accumulated

x.zeroGrad();
x.getGrad();   // [0, 0]
```

Accumulation is useful: call `backward()` once per example and take a single optimizer step to average over a
minibatch (see the [MNIST tutorial](Tutorial-MNIST)). It also means that **the same tensor used twice in one
expression** receives the sum of both contributions:

```java
import tensor.Tensor;
import tensor.TensorOps;

Tensor x = new Tensor(new int[]{2}, new float[]{1f, 2f}, true);
TensorOps.add(x, x).backward(new Tensor(new int[]{2}, new float[]{1f, 1f}));
x.getGrad();   // [2, 2]
```

## zeroGrad

```text
void zeroGrad()
```

Clears the gradients of this tensor **and every tensor it was computed from**. Call it on a parameter to reset that
parameter. Gradients that were never set stay `null`.

Typical loop order: forward, `backward()`, update parameters, `zeroGrad()` (or clear inside your update step).

## Updating parameters

The in-place ops `TensorOps.add_` and `subtract_` throw for tensors that require grad, so a gradient-descent update is
computed with ordinary ops and then **copied into the parameter's storage**:

```java
import tensor.Tensor;
import tensor.TensorOps;

import java.util.List;

static void sgdStep(List<Tensor> params, float lr) {
    for (Tensor p : params) {
        Tensor grad = p.getGrad();
        if (grad == null) {
            continue;                                  // parameter was not used
        }
        Tensor scaled = TensorOps.multiply(grad, TensorOps.broadcast(grad.getShape(), new Tensor(lr)));
        Tensor updated = TensorOps.subtract(p, scaled);          // p - lr * grad
        p.getStorage().copyFromHost(updated.getStorage().toHostArray());
        p.zeroGrad();
    }
}
```

Writing into the storage changes the parameter's values without touching its autograd history, which is what an
optimizer should do. `nn.Module.parameters()` gives you the list to pass in.

## Minibatches without batched tensors

Because [`matmul`](Tensor-Operations#matmul) is 2-D only and [`nn.Linear`](nn-Linear) takes a single column, a
minibatch is a loop. Add up the per-example losses, average them, and call `backward()` once on the mean:

```java
import nn.Functions;
import nn.Module;
import tensor.Tensor;
import tensor.TensorOps;

static float batchStep(Module model, Tensor[] inputs, Tensor[] targets) {
    Tensor total = null;
    for (int i = 0; i < inputs.length; i++) {
        Tensor loss = Functions.cross_entropy_loss(model.forward(inputs[i]), targets[i]);
        total = (total == null) ? loss : TensorOps.add(total, loss);
    }
    Tensor mean = TensorOps.multiply(total, new Tensor(1f / inputs.length));
    mean.backward();                                   // one backward for the whole batch
    return mean.get(new int[]{0});
}
```

## Defining your own differentiable operation

Most programs only use `TensorOps`. To add an operation, create the result, mark it as requiring grad, and register a
backward function with the inputs it depends on:

```text
void setBackward(Runnable backwardFunction, Tensor... parents)
void addGrad(Tensor gradient)
```

`setBackward` only takes effect when the result has `requiresGrad = true`. Inside the `Runnable`, read the result's
gradient with `out.getGrad()` and push contributions to each parent with `parent.addGrad(...)`. `addGrad` throws
`IllegalArgumentException("Gradient shape mismatch.")` if the shape differs from the parent's.

```java
import tensor.Tensor;
import tensor.TensorOps;

// y = 3 * x, built from existing ops so the backward is automatic.
static Tensor triple(Tensor x) {
    Tensor three = TensorOps.broadcast(x.getShape(), new Tensor(3f));
    return TensorOps.multiply(x, three);
}
```

Composing existing ops, as above, is almost always simpler than writing a backward by hand and gives correct
gradients for free. The numerically stable `softmax` and `log_softmax` in [nn.Functions](nn-Functions) are built this
way.

## Limits

- No `no_grad` mode: operations on tensors that require grad always record history. To run inference without
  building a graph, use copies of the weights created with `requiresGrad = false`, or just ignore the recorded graph.
- No higher-order gradients: gradients returned by `getGrad()` are plain tensors.
- Gradients exist only for tensors with `requiresGrad = true`.

See also: [Tensor](Tensor), [Tensor Operations](Tensor-Operations), [nn.Module](nn-Module).
