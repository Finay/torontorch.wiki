# Quickstart

This page walks through the four things you do most often: create tensors, compute gradients, build a model, and
train it. It assumes you have [installed](Installation) torontorch.

## 1. Tensors

A tensor is an n-dimensional array of `float`. Build one from a shape and a flat, row-major data array:

```java
import tensor.Device;
import tensor.Tensor;

Tensor a = new Tensor(new int[]{2, 3}, new float[]{1f, 2f, 3f, 4f, 5f, 6f});

a.getShape();                    // [2, 3]
a.get(new int[]{1, 2});          // 6.0
a.set(new int[]{0, 0}, 10f);     // change one element

Tensor zeros = Tensor.zeroes(new int[]{2, 2}, Device.CPU, false);
Tensor ones  = Tensor.ones(new int[]{2, 2}, Device.CPU, false);
Tensor noise = Tensor.random(new int[]{2, 2}, Device.CPU, false);   // standard normal
Tensor scalar = new Tensor(3.5f);                                    // shape [1]
```

More in [Tensor](Tensor).

## 2. Operations

Operations are static methods on `TensorOps`. Binary element-wise operations need two tensors of the **same shape**;
there is no automatic broadcasting.

```java
import tensor.Tensor;
import tensor.TensorOps;

Tensor x = new Tensor(new int[]{3}, new float[]{1f, 2f, 3f});
Tensor y = new Tensor(new int[]{3}, new float[]{4f, 5f, 6f});

TensorOps.add(x, y);        // [5, 7, 9]
TensorOps.multiply(x, y);   // [4, 10, 18]
TensorOps.dot(x, y);        // [32]   (shape [1])

Tensor m = new Tensor(new int[]{2, 3}, new float[]{1f, 2f, 3f, 4f, 5f, 6f});
TensorOps.matmul(m, m.transpose());   // [2, 2]: [[14, 32], [32, 77]]
```

More in [Tensor Operations](Tensor-Operations).

## 3. Gradients

Create a tensor with `requiresGrad = true`, build an expression from it, and call `backward()` on a one-element
result. Gradients appear in `getGrad()`.

```java
import tensor.Tensor;
import tensor.TensorOps;

Tensor x = new Tensor(new int[]{3}, new float[]{1f, 2f, 3f}, true);
Tensor w = new Tensor(new int[]{3}, new float[]{4f, 5f, 6f}, true);

Tensor y = TensorOps.dot(x, w);
y.backward();

x.getGrad();   // [4, 5, 6]  (the values of w)
w.getGrad();   // [1, 2, 3]  (the values of x)
```

Gradients **accumulate** into leaf tensors across calls to `backward()`. Call `zeroGrad()` to clear them. See
[Autograd](Autograd) for the details.

## 4. A model and a training loop

This fits the line `y = 2x + 1` with a single `nn.Linear` layer. torontorch has no optimizer class yet, so the update
step is a short helper that you can copy.

```java
import nn.Functions;
import nn.Linear;
import tensor.Device;
import tensor.Tensor;
import tensor.TensorOps;

import java.util.List;
import java.util.Random;

public class FitLine {
    // w -= lr * grad, then clear the gradient
    static void sgdStep(List<Tensor> params, float lr) {
        for (Tensor p : params) {
            Tensor grad = p.getGrad();
            if (grad == null) {
                continue;
            }
            Tensor scaled = TensorOps.multiply(grad, TensorOps.broadcast(grad.getShape(), new Tensor(lr)));
            Tensor updated = TensorOps.subtract(p, scaled);
            p.getStorage().copyFromHost(updated.getStorage().toHostArray());
            p.zeroGrad();
        }
    }

    public static void main(String[] args) {
        Random random = new Random(0);
        Linear model = new Linear(1, 1, Device.CPU, random);

        for (int step = 0; step < 300; step++) {
            float x = random.nextFloat() * 4f - 2f;
            Tensor input = new Tensor(new int[]{1, 1}, new float[]{x});
            Tensor target = new Tensor(new int[]{1, 1}, new float[]{2f * x + 1f});

            Tensor loss = Functions.mse_loss(model.forward(input), target);
            loss.backward();
            sgdStep(model.parameters(), 0.05f);
        }

        System.out.println("w = " + model.parameters().get(0).get(new int[]{0, 0}));   // 2.0
        System.out.println("b = " + model.parameters().get(1).get(new int[]{0, 0}));   // about 1.0
    }
}
```

Points to notice:

- **Inputs are columns.** `Linear` takes a `[in_features, 1]` tensor and returns `[out_features, 1]`.
  See [nn.Linear](nn-Linear).
- **The update is written into the parameter's storage** with `copyFromHost`. The in-place ops
  (`TensorOps.add_`, `subtract_`) refuse tensors that require grad, so they cannot be used on parameters.
- **`zeroGrad()`** is called after each step so the next `backward()` starts from zero.

## 5. Save and load

```java
import nn.Linear;
import tensor.Device;

import java.io.IOException;

Linear model = new Linear(1, 1, Device.CPU);          // the trained model from step 4
model.toFile("model.bin");

Linear restored = new Linear(1, 1, Device.CPU);
restored.fromFile("model.bin");                        // same weights as `model`
```

See [Saving and Loading](Saving-and-Loading).

## 6. A real dataset

For a complete classifier, with data loading, a multi-layer model and evaluation, follow
[Tutorial: Training an MNIST Classifier](Tutorial-MNIST).
