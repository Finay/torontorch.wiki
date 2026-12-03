# Tutorial: Training an MNIST Classifier

This tutorial builds a digit classifier step by step. The finished program is a single file that uses only torontorch
and the JDK. It trains a small network on the 60,000 MNIST training images and reaches about **96% accuracy on the
10,000 test images** (95.7% in our run) after three epochs, in about a minute on a laptop CPU.

You will use:

- [`MNISTLoader`](Data-Loading#mnistloader) to download the data and serve random batches,
- [`Linear`](nn-Linear), `ReLU` and [`Sequential`](nn-Sequential) to build the model,
- [`Functions.cross_entropy_loss`](nn-Functions#cross_entropy_loss) for the loss,
- [autograd](Autograd) to get gradients, and a short function for the weight update,
- [`Module.toFile`](Saving-and-Loading) to save the result.

If you have not set up the dependency yet, start with [Installation](Installation).

## 1. The data

MNIST is 28 × 28 grayscale images of handwritten digits `0` to `9`. `MNISTLoader` downloads the files the first time
and caches them in the folder you give it.

```java
import data.Dataloader;
import data.MNISTLoader;
import tensor.Device;

import java.nio.file.Paths;
import java.util.Random;

Random random = new Random(42);                        // makes the run repeatable
String mirror = "https://ossci-datasets.s3.amazonaws.com/mnist/";

MNISTLoader train = new MNISTLoader(Paths.get("data", "mnist"), mirror, true, Device.CPU, random);
MNISTLoader test = new MNISTLoader(Paths.get("data", "mnist"), mirror, false, Device.CPU, random);

Dataloader.Batch batch = train.getBatch(32);
// batch.getImages(): shape [32, 28, 28], pixels in [0, 1]
// batch.getLabels(): shape [32], the digit of each image
```

## 2. The model

A `Linear` layer takes a **column** of numbers, so each 28 × 28 image becomes a column of 784 pixels. The network is
784 inputs → 128 hidden units → 10 outputs (one score per digit):

```java
import nn.Linear;
import nn.Module;
import nn.ReLU;
import nn.Sequential;
import tensor.Device;

import java.util.Random;

Random random = new Random(42);
Module model = new Sequential(new Module[]{
        new Linear(784, 128, Device.CPU, random),
        new ReLU(),
        new Linear(128, 10, Device.CPU, random)
});
```

The output of the last layer is 10 raw scores, called **logits**. Do not apply softmax: the loss takes logits.

## 3. One example through the model

```java
import nn.Functions;
import nn.Linear;
import nn.Module;
import nn.ReLU;
import nn.Sequential;
import tensor.Device;
import tensor.Tensor;

import java.util.Random;

Random random = new Random(42);
Module model = new Sequential(new Module[]{            // the model from step 2
        new Linear(784, 128, Device.CPU, random),
        new ReLU(),
        new Linear(128, 10, Device.CPU, random)});

float[] pixels = new float[784];            // one image, flattened
float[] hot = new float[10];
hot[7] = 1f;                                // the true digit is 7

Tensor image = new Tensor(new int[]{784, 1}, pixels);
Tensor target = new Tensor(new int[]{10, 1}, hot);

Tensor logits = model.forward(image);                          // [10, 1]
Tensor loss = Functions.cross_entropy_loss(logits, target);    // [1]
loss.backward();                                               // fills in every weight's gradient
```

After `backward()`, every parameter in `model.parameters()` has a gradient in `getGrad()`.

## 4. A minibatch

Matrix multiplication in torontorch is 2-D, so a batch is a loop over examples. To train on a batch, run each example
through the model, add the losses together, divide by the batch size, and call `backward()` **once** on the average.
The gradient of that average is the average gradient.

## 5. The update step

There is no optimizer class yet, so the update `w ← w − lr · grad` is a few lines. It writes the result into each
parameter's storage because the in-place operations refuse tensors that require grad:

```java
import tensor.Tensor;
import tensor.TensorOps;

import java.util.List;

static void sgdStep(List<Tensor> params, float lr) {
    for (Tensor p : params) {
        Tensor grad = p.getGrad();
        if (grad == null) {
            continue;
        }
        Tensor scaled = TensorOps.multiply(grad, TensorOps.broadcast(grad.getShape(), new Tensor(lr)));
        Tensor updated = TensorOps.subtract(p, scaled);
        p.getStorage().copyFromHost(updated.getStorage().toHostArray());
        p.zeroGrad();                     // clear the gradient for the next step
    }
}
```

## 6. The complete program

Save this as `TrainMnist.java`:

```java
import data.Dataloader;
import data.MNISTLoader;
import nn.Functions;
import nn.Linear;
import nn.Module;
import nn.ReLU;
import nn.Sequential;
import tensor.Device;
import tensor.Tensor;
import tensor.TensorOps;

import java.io.IOException;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

public class TrainMnist {
    static final int PIXELS = MNISTLoader.ROWS * MNISTLoader.COLS;   // 784
    static final int CLASSES = 10;

    public static void main(String[] args) throws IOException {
        Random random = new Random(42);
        String mirror = "https://ossci-datasets.s3.amazonaws.com/mnist/";
        MNISTLoader train = new MNISTLoader(Paths.get("data", "mnist"), mirror, true, Device.CPU, random);
        MNISTLoader test = new MNISTLoader(Paths.get("data", "mnist"), mirror, false, Device.CPU, random);

        Module model = new Sequential(new Module[]{
                new Linear(PIXELS, 128, Device.CPU, random),
                new ReLU(),
                new Linear(128, CLASSES, Device.CPU, random)
        });

        int batchSize = 32;
        float learningRate = 0.05f;
        int stepsPerEpoch = train.size() / batchSize;

        for (int epoch = 1; epoch <= 3; epoch++) {
            double lossSum = 0;
            for (int step = 0; step < stepsPerEpoch; step++) {
                Dataloader.Batch batch = train.getBatch(batchSize);
                lossSum += trainStep(model, batch, learningRate);
            }
            System.out.printf("epoch %d  loss %.4f%n", epoch, lossSum / stepsPerEpoch);
        }

        Dataloader.Batch everything = test.getBatch(test.size());
        System.out.printf("test accuracy %.2f%%%n", 100 * accuracy(model, everything));

        model.toFile("model.bin");
    }

    /** One minibatch: forward and loss for every example, one backward, one weight update. */
    static double trainStep(Module model, Dataloader.Batch batch, float learningRate) {
        float[] images = batch.getImages().getStorage().toHostArray();
        float[] labels = batch.getLabels().getStorage().toHostArray();
        int n = labels.length;

        Tensor total = null;
        for (int i = 0; i < n; i++) {
            Tensor logits = model.forward(image(images, i));
            Tensor loss = Functions.cross_entropy_loss(logits, oneHot((int) labels[i]));
            total = (total == null) ? loss : TensorOps.add(total, loss);
        }

        Tensor mean = TensorOps.multiply(total, new Tensor(1f / n));   // average loss
        mean.backward();
        sgdStep(model.parameters(), learningRate);
        return mean.get(new int[]{0});
    }

    static double accuracy(Module model, Dataloader.Batch batch) {
        float[] images = batch.getImages().getStorage().toHostArray();
        float[] labels = batch.getLabels().getStorage().toHostArray();

        int correct = 0;
        for (int i = 0; i < labels.length; i++) {
            float[] scores = model.forward(image(images, i)).getStorage().toHostArray();
            if (argmax(scores) == (int) labels[i]) {
                correct++;
            }
        }
        return (double) correct / labels.length;
    }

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

    /** Image number i of a batch, as a [784, 1] column. */
    static Tensor image(float[] allImages, int i) {
        float[] pixels = Arrays.copyOfRange(allImages, i * PIXELS, (i + 1) * PIXELS);
        return new Tensor(new int[]{PIXELS, 1}, pixels);
    }

    static Tensor oneHot(int digit) {
        float[] hot = new float[CLASSES];
        hot[digit] = 1f;
        return new Tensor(new int[]{CLASSES, 1}, hot);
    }

    static int argmax(float[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) {
            if (values[i] > values[best]) {
                best = i;
            }
        }
        return best;
    }
}
```

Expected output (your numbers will differ slightly):

```text
epoch 1  loss 0.3619
epoch 2  loss 0.1956
epoch 3  loss 0.1475
test accuracy 95.72%
```

The loss falls each epoch, and the test accuracy is measured on images the model never trained on. The run takes
roughly a minute, and `model.bin` is 407,080 bytes: 4 bytes for each of the 101,770 parameters.

## 7. Using the saved model

`model.toFile("model.bin")` wrote the weights. To use them later, build the same architecture and load:

```java
import nn.Linear;
import nn.Module;
import nn.ReLU;
import nn.Sequential;
import tensor.Device;
import tensor.Tensor;

import java.io.IOException;
import java.util.Random;

static Module loadModel() throws IOException {
    Random random = new Random(0);                       // the values are overwritten by the file
    Module model = new Sequential(new Module[]{
            new Linear(784, 128, Device.CPU, random),
            new ReLU(),
            new Linear(128, 10, Device.CPU, random)});
    model.fromFile("model.bin");
    return model;
}
```

## Things to try

- Change `learningRate`, `batchSize`, or the hidden width `128` and watch the loss.
- Add another `Linear` and `ReLU` pair to make the network deeper.
- Plot the loss each epoch with a [`GraphPanel`](Visualization).
- Train on a GPU by passing `Device.CUDA` everywhere a `Device` is taken (see [Devices](Devices)).

## Where the demo project differs

[torontorch-mnist-demo](https://github.com/Finay/torontorch-mnist-demo) is the same idea split into small classes
(`Sgd`, `Trainer`, `TrainMNIST`) with command-line flags and unit tests.

See also: [Data Loading](Data-Loading), [nn.Functions](nn-Functions), [Autograd](Autograd).
