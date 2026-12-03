# Visualization

The `gui` package opens Swing windows so you can watch a training run: line graphs of values such as the loss, and a
live hardware monitor. It needs a desktop environment, so it does not work on a headless server (Swing throws
`HeadlessException`).

```text
class gui.GUI              // factory
class gui.DisplayWindow    // a window that stacks components vertically
class gui.HardwareWindow extends DisplayWindow
class gui.GraphPanel extends javax.swing.JPanel
class gui.GraphPanel.Line
```

All window methods can be called from any thread. They hop onto the Swing event thread for you, so you can update a
graph from your training loop without extra code.

## GUI

```text
static DisplayWindow createWindow(String title)
static HardwareWindow createHardwareWindow()
static void deleteWindow(DisplayWindow window)
```

| Method | Description |
|---|---|
| `createWindow(title)` | Creates an empty window (800 × 600, resizable, minimum 400 × 300). It is **not shown** until you call `show()`. |
| `createHardwareWindow()` | Creates the hardware monitor window described below. |
| `deleteWindow(window)` | Closes and releases the window. Does nothing for `null`. Closing it with the window's X button also works. |

`DisplayWindow` and `HardwareWindow` have package-private constructors: always create them through `GUI`.

## DisplayWindow

```text
void addComponent(JComponent component)
void show()
void dispose()
```

| Method | Description |
|---|---|
| `addComponent(c)` | Appends a Swing component below the existing ones, left aligned, with a gap between. The window scrolls if the content is taller than the window. |
| `show()` | Makes the window visible. |
| `dispose()` | Closes the window and frees its resources. |

## GraphPanel

```text
GraphPanel(String title)
GraphPanel(String title, String xAxisTitle, String yAxisTitle)
GraphPanel(String title, String xAxisTitle, String yAxisTitle, int gridLines)
Line addLine(String name, double[] xpoints, double[] ypoints)
Line addLine(double[] xpoints, double[] ypoints)
void Line.update(double[] xpoints, double[] ypoints)
```

A line chart that plots any number of lines with a legend.

| Parameter | Description |
|---|---|
| `title` | Title drawn above the plot. Use an empty string for none. |
| `xAxisTitle`, `yAxisTitle` | Axis labels. Default empty. |
| `gridLines` | Number of grid divisions per axis. Default 4. |
| `name` | Legend label. If empty, the line is called "Line 1", "Line 2", and so on. |
| `xpoints`, `ypoints` | The data, of equal, non-zero length. The arrays are copied. |

`addLine` returns a `Line`. Keep it and call `line.update(newX, newY)` to replace the data and redraw, which is how you
make a live loss curve. Each line gets its own colour automatically.

> **Axis ranges.** Both axes start at **0**, and the upper limits follow the largest values in the data. This suits
> quantities such as loss, accuracy and counts. Negative values are not supported, because they would fall outside the
> plot.

The panel is a normal `JPanel` (preferred size 700 × 350), so you can also put it in your own Swing layout.

## Example: plot a training curve

```java
import gui.DisplayWindow;
import gui.GUI;
import gui.GraphPanel;

static void plotLoss() {
    GraphPanel graph = new GraphPanel("Training loss", "epoch", "loss");
    GraphPanel.Line line = graph.addLine("train", new double[]{0}, new double[]{2.3});

    DisplayWindow window = GUI.createWindow("Training");
    window.addComponent(graph);
    window.show();

    double[] epochs = new double[10];
    double[] losses = new double[10];
    for (int epoch = 0; epoch < 10; epoch++) {
        epochs[epoch] = epoch;
        losses[epoch] = 2.3 / (1 + epoch);           // stand-in for a real loss
        line.update(epochs, losses);                 // redraw with the new data
    }

    // GUI.deleteWindow(window);                     // when you are done
}
```

Several lines on one chart:

```java
import gui.GraphPanel;

GraphPanel accuracy = new GraphPanel("Accuracy", "epoch", "fraction");
accuracy.addLine("train", new double[]{0, 1, 2}, new double[]{0.5, 0.8, 0.9});
accuracy.addLine("test", new double[]{0, 1, 2}, new double[]{0.45, 0.75, 0.85});
```

## HardwareWindow

```java
import gui.GUI;
import gui.HardwareWindow;

HardwareWindow hardware = GUI.createHardwareWindow();
hardware.show();       // starts updating once a second
```

A window titled "Hardware Usage" with three progress bars, refreshed every second while it is open:

| Bar | Shows |
|---|---|
| Process CPU | CPU load of this JVM process, as a percentage. |
| System RAM | Used physical memory of the machine, with used and total size. |
| JVM Heap | Java heap in use out of the maximum. |

A bar reads "Unavailable" if the JVM cannot report that value (for example CPU load on some platforms).
Refreshing starts with `show()` and stops when the window is closed or disposed. It relies on the JDK's
`com.sun.management` extensions, which are present in standard Oracle and OpenJDK builds.

See also: [Examples](Examples), [Tutorial: MNIST](Tutorial-MNIST).
