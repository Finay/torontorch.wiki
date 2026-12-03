# Examples

## SinTrainingDemo

`demos.SinTrainingDemo` ships in the torontorch source tree. It trains a tiny network to approximate `sin(x)` for `x`
between 0 and 2π, using only `TensorOps` and a backend for the weight updates. It runs on the CPU in a couple of
seconds.

Run it from a checkout:

```text
git clone https://github.com/Finay/torontorch.git
cd torontorch
mvn -q compile
java -cp target/classes demos.SinTrainingDemo
```

It prints the loss every 100 epochs and then a table comparing `sin(x)` with the network's prediction:

```text
Epoch 5000 | Loss: 0.001370

Actual vs Predicted:
x=1.57 | sin(x)=1.0000 | predicted=1.0612
x=3.14 | sin(x)=-0.0000 | predicted=-0.0145
x=4.71 | sin(x)=-1.0000 | predicted=-1.0582
```

(The exact numbers vary slightly between runs.)

What it demonstrates:

- building parameters with `Tensor.random` and `Tensor.zeroes` and `requiresGrad = true`;
- composing `multiply`, `add`, `relu` and `mean` into a model;
- backpropagating with `loss.backward()`;
- updating parameters in place through the backend (`backend.subtract_`), which, unlike
  `TensorOps.subtract_`, has no `requiresGrad` restriction (see [Devices](Devices#backends-advanced));
- clearing gradients with `zeroGrad()` after every step.

## MNIST digit classifier

<https://github.com/Finay/torontorch-mnist-demo> is a complete, separate project that depends on torontorch from
GitHub Packages. It trains a `784 → 128 → 10` network on MNIST and reaches about **96.6% test accuracy after 5
epochs** on the CPU, at roughly 15 to 20 seconds per epoch.

```text
git clone https://github.com/Finay/torontorch-mnist-demo.git
cd torontorch-mnist-demo
gh auth refresh -h github.com -s read:packages      # once: lets Maven read the package
./run.sh train --epochs 5
./run.sh test
```

Options include `--epochs`, `--lr`, `--batch`, `--hidden`, `--seed`, `--save` and `--load`. See the project's README.

It uses `nn.Linear`, `nn.ReLU`, `nn.Sequential`, `Functions.cross_entropy_loss`, `MNISTLoader` and
`Module.toFile`/`fromFile`, plus a few dozen lines of its own for the optimizer step and the batch loop. The
[MNIST tutorial](Tutorial-MNIST) walks through the same code.

## Snippets from these docs

- [Quickstart](Quickstart): fit a line with `Linear` and a hand-written SGD step.
- [nn.Module](nn-Module): write a custom module.
- [Autograd](Autograd): minibatch loss averaging.
- [Visualization](Visualization): a live loss graph.
