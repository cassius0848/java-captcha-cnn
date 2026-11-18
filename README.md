# Java CNN CAPTCHA Recognition

A Java course project that recognizes **four-digit synthetic CAPTCHA images** with a convolutional neural network (CNN). Run `Main.java` in your IDE to open a minimal Swing window. Image generation, model training, and prediction all run locally through Java code.

中文简介：使用 Java 生成、训练并识别四位数字验证码；运行 `Main.java` 即可打开最简演示窗口。

## Quick Start（快速运行）

1. Install **JDK 17 or later**. Set both the IDE's Project SDK and Maven JDK to a compatible JDK. A Java 8 runtime alone is insufficient.
2. Open the directory containing `pom.xml` as a Maven project in IntelliJ IDEA or Eclipse. Allow Maven to download the dependencies.
3. Set the run configuration's **Working directory** to the project root.
4. Open `src/main/java/edu/captcha/Main.java` and run its `main()` method.
5. Click **生成验证码 (Generate CAPTCHA)**, then **识别 (Recognize)**. The window displays the prediction and the correct answer after recognition.

The repository includes a trained model at `models/captcha-cnn.zip`. You can run the demo without retraining. The first launch needs dependency downloads and native-library extraction. After a successful setup, the demo works offline.

中文提示：项目与 Maven 均使用 JDK 17+；工作目录设为包含 `pom.xml` 的根目录。仓库附带训练模型，首次配置成功后可以离线演示。

The window uses the default Swing appearance and contains only an image, two buttons, and two result labels:

![Minimal recognition window](reports/gui-preview.png)

### Optional PowerShell Commands

Set `JAVA_HOME` to your actual JDK installation before using the script:

```powershell
.\run.ps1                  # Open the demo window
.\run.ps1 -Mode check      # Run the integration checks
.\run.ps1 -Mode train -Epochs 12 -Samples 12000
.\run.ps1 -Mode evaluate   # Evaluate the saved model
```

On Linux x86_64, you can compile with Maven and run the checks directly:

```sh
mvn -B compile dependency:build-classpath -Dmdep.outputFile=target/classpath.txt
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 java -Xmx2g -cp "target/classes:$(cat target/classpath.txt)" edu.captcha.SelfTest
# On a graphical desktop, replace SelfTest with Main to open the window.
```

DL4J/ND4J use native libraries for numerical computation. The Java code defines the network, training, and prediction workflow; this project does not implement a numerical backend from scratch. The dependencies provide Windows/Linux x86_64 backends. Other architectures require separate compatibility checks. The included experiment was run on Windows; the Linux command is an alternative launch procedure.

## Results of the Included Model（附带模型的实测结果）

Environment: Windows x86_64, JDK 21, DL4J 1.0.0-M2.1, CPU backend. Training ran for **12 epochs with 10,000 images per epoch**. Epoch 7 was selected using validation full-code accuracy. Each test condition contains 1,000 images from held-out code strings.

| Difficulty | Character accuracy | Full-code accuracy | Entire codes correct |
|---|---:|---:|---:|
| Easy | 99.950% | 99.8% | 998 / 1000 |
| Medium | 99.875% | 99.5% | 995 / 1000 |
| Hard | 98.875% | 95.5% | 955 / 1000 |

These results describe the distribution produced by this project's generator. They do not establish performance on arbitrary real-world CAPTCHA images. Per-image predictions are available in `reports/`. Red text in the sample grid marks incorrect predictions.

中文说明：字符准确率按每一位计分，整串准确率要求四位全对；上述结果仅适用于本项目生成器的测试分布。

![Hard-condition test examples](reports/hard-examples.png)

## Model Architecture（模型结构）

```text
Input: [batch, 1, 40, 128], normalized grayscale
  -> Conv 3x3, 8 channels + ReLU -> MaxPool 2x2
  -> Conv 3x3, 16 channels + ReLU -> MaxPool 2x2
  -> Conv 3x3, 24 channels + ReLU -> MaxPool 2x2
  -> Flatten (inserted by DL4J) -> Dense 192 + ReLU
  |-> Softmax, 10 classes: digit position 1
  |-> Softmax, 10 classes: digit position 2
  |-> Softmax, 10 classes: digit position 3
  `-> Softmax, 10 classes: digit position 4
```

The model has **381,280 trainable parameters**. Four classification heads share the CNN features. Each head predicts one digit from 0 to 9. Training minimizes the sum of four cross-entropy losses, using Adam with an initial learning rate of 0.001 and L2 regularization of 0.0001.

For a label such as `0387`, the four targets are `[0, 3, 8, 7]`. Predictions are combined as strings to preserve leading zeros. Images are 128 pixels wide and 40 pixels high; tensors use NCHW order.

`CaptchaNetwork.predict()` receives **only image pixels**. Correct labels are used for supervised training and result comparison. Neither filenames nor the generator's answer are passed to the prediction network.

中文要点：整张图片输入共享 CNN，四个输出分别预测四个位置；`0387` 始终按字符串保留开头的零，预测函数不读取答案。

## Data and Evaluation（数据与实验设计）

`CaptchaGenerator` uses Java2D to vary font, size, position, rotation, color, and interference. It uses three Java logical fonts: SansSerif, Monospaced, and Serif. Their actual appearance can differ across operating systems.

| Difficulty | Interference lines | Noise dots | Maximum rotation |
|---|---:|---:|---:|
| Easy | 0 | 0 | ±3° |
| Medium | 2 | 28 | ±9° |
| Hard | 5 | 80 | ±17° |

All 10,000 four-digit strings are shuffled with a fixed seed and split **before rendering**:

- **8,000 training strings**;
- **1,000 validation strings**;
- **1,000 test strings**.

No complete code string belongs to more than one split. Each training epoch renders new images, mixing 20% easy, 60% medium, and 20% hard samples.

A fixed set of 600 medium-condition images is used for validation. The best checkpoint is selected by **validation full-code accuracy**. After training, the selected checkpoint is evaluated on 1,000 test images at each difficulty.

中文要点：先按完整数字串划分训练、验证和测试集合，再生成图片；验证集选择模型，测试集用于最终报告。

### Report Files

| File | Contents |
|---|---|
| `reports/training.csv` | Mean minibatch loss, validation character/full-code accuracy, and time per epoch |
| `reports/evaluation.csv` | Final test metrics for all three conditions |
| `reports/*-predictions.csv` | Expected label, prediction, and correctness for every test image |
| `reports/*-examples.png` | A fixed sample of 24 test images and their predictions |
| `models/training-info.txt` | Configuration and selected epoch of the included model |
| `reports/model-sha256.txt` | SHA-256 checksum identifying the model used for the reports |

**Character accuracy** counts correct digit positions. **Full-code accuracy** counts an image as correct only if all four digits match. The reported average inference time is batched network-computation time divided by sample count; it excludes image generation and is not single-image end-to-end latency.

When opening the prediction CSV files in Excel, import the expected and predicted code columns as text to retain leading zeros.

The minimal window always generates medium-condition images. Run evaluation separately through `run.ps1 -Mode evaluate`, or run `TrainMain.main()` with the program arguments `--evaluate 1000`.

## Java Technologies and Design Principles（Java 技术与编程思想）

The implementation uses object-oriented responsibility separation, Swing event listeners, `SwingWorker` background tasks, collections and generics, enums, file I/O, exception handling, and explicit resource cleanup. Records, lambdas, method references, and the DL4J Builder API also appear in the code.

For explanations tied to actual source files, an English speaking script, Chinese study notes, and likely questions, read the [Project Defense Guide（答辩讲解）](docs/答辩讲解.md).

## Suggested Code Reading Order

| File | Responsibility |
|---|---|
| `CaptchaGenerator.java` | Generate images and split code strings |
| `ImagePreprocessor.java` | Resize, convert to grayscale, and normalize |
| `CaptchaNetwork.java` | Build/save/load the CNN and predict four digits |
| `TrainingBatch.java` | Create minibatches containing images and four sets of targets |
| `TrainMain.java` | Train, validate, and select a checkpoint |
| `Evaluator.java` | Evaluate predictions and generate reports |
| `Main.java` | Display the minimal Swing demo |
| `SelfTest.java` | Check splits, leading zeros, gradients, Softmax, and model save/load consistency |

Running `TrainMain.main()` without arguments trains for 12 epochs with 12,000 images per epoch and replaces the current model and training reports. Pass `12 10000` to use the included experiment's epoch/sample counts. A short run such as `2 2000` can demonstrate the training procedure, but does not represent the full experiment's performance.

中文提示：`Main` 用于展示，`TrainMain` 用于训练。重新训练会更新模型及报告；默认每轮 12,000 张，与仓库附带模型实际使用的每轮 10,000 张有所不同。

## Suggested Live Demonstration（现场演示顺序）

1. Run `Main.main()` and generate and recognize several images.
2. Compare predictions with the answers. Explain image preprocessing and the four output heads.
3. Open `reports/hard-examples.png` to discuss both successful and failed predictions.
4. Open `reports/evaluation.csv` and distinguish character accuracy from full-code accuracy.
5. Show `CaptchaNetwork.java` and `TrainMain.java` to explain the network, loss, and validation-based selection.

The current task is limited to four horizontally arranged digits in a controlled synthetic style. Variable-length codes, letters, severe character overlap, a segmentation-method baseline, and held-out-font experiments have not been implemented.

## References

- [DL4J computation graphs and multiple outputs](https://deeplearning4j.konduit.ai/en-1.0.0-m1.1/deeplearning4j/reference/computation-graph)
- [DL4J official examples, including MultiDigitNumberRecognition](https://github.com/deeplearning4j/deeplearning4j-examples/blob/master/dl4j-examples/README.md)

The project code was written for this implementation using DL4J/ND4J APIs. It contains no automation for third-party websites.
