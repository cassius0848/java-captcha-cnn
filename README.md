# Java CNN 数字验证码识别

一个用于课程展示的 Java 项目：在编辑器中运行 `Main.java`，弹出简单的 Swing 窗口，生成并识别固定 **4 位数字验证码**。数据生成、模型训练、模型预测均用 Java 完成，没有 Python 服务或在线识别 API。

## 直接运行

1. 安装 **JDK 17 或更新版本**。只有 Java 8/JRE 不够；编辑器中的 Project SDK 和 Maven JDK 都要设为 JDK 17+。
2. 在 IntelliJ IDEA 或 Eclipse 中，将含 `pom.xml` 的本目录作为 Maven 项目导入，等待依赖下载。
3. 将运行配置的 **Working directory 设为项目根目录**。
4. 打开 `src/main/java/edu/captcha/Main.java`，点击 `main()` 旁边的运行按钮。
5. 窗口只保留验证码图片、“生成验证码”和“识别”两个按钮。点击“识别”后显示预测结果及正确答案。

仓库附带真实训练得到的 `models/captcha-cnn.zip`，可以直接预测。首次运行需下载 Maven 依赖并解压原生数学库；下载完成并成功启动过后，演示不依赖网络。

最简窗口预览（Swing 默认样式）：

![最简识别窗口](reports/gui-preview.png)

## 附带模型的实测结果

Windows x86_64 / JDK 21 / DL4J 1.0.0-M2.1；训练 12 轮、每轮 10,000 张，按验证集整串准确率保存第 7 轮模型。以下每组均为 1,000 张独立测试图片：

| 难度 | 字符准确率 | 整串准确率 | 整串正确数 |
|---|---:|---:|---:|
| 简单 | 99.950% | 99.8% | 998 / 1000 |
| 中等 | 99.875% | 99.5% | 995 / 1000 |
| 困难 | 98.875% | 95.5% | 955 / 1000 |

这些指标仅描述本项目生成器的测试分布。完整逐张记录见 `reports/`，困难样本预览如下，图中红色文字表示识别错误：

![困难难度测试样本](reports/hard-examples.png)

Windows PowerShell 的可选命令（先设置 `JAVA_HOME` 为实际 JDK 路径）：

```powershell
.\run.ps1                  # 弹出演示窗口
.\run.ps1 -Mode check      # 执行集成检查
.\run.ps1 -Mode train -Epochs 12 -Samples 12000
.\run.ps1 -Mode evaluate
```

在 Linux x86_64 环境中，也可以用 Maven 编译后运行 Java：

```sh
mvn -B compile dependency:build-classpath -Dmdep.outputFile=target/classpath.txt
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 java -Xmx2g -cp "target/classes:$(cat target/classpath.txt)" edu.captcha.SelfTest
# 有图形桌面时，将 SelfTest 替换为 Main 即可打开窗口。
```

底层计算通过 DL4J/ND4J 的原生库执行；“Java 训练”指用 Java 编写模型、损失、训练和预测流程，并非手写数学库。依赖支持 Windows/Linux x86_64；其他 CPU 架构需另行检查后端支持。

## 模型怎样识别四位数字

```text
输入：[batch, 1, 40, 128]，灰度并归一化
  → Conv 3×3, 8 通道 + ReLU → MaxPool 2×2
  → Conv 3×3, 16 通道 + ReLU → MaxPool 2×2
  → Conv 3×3, 24 通道 + ReLU → MaxPool 2×2
  → Flatten（DL4J 自动插入）→ Dense 192 + ReLU
  ├→ Softmax 10 类，预测第 1 位
  ├→ Softmax 10 类，预测第 2 位
  ├→ Softmax 10 类，预测第 3 位
  └→ Softmax 10 类，预测第 4 位
```

总参数量 **381,280**。四个输出各自进行 0—9 分类，以四个交叉熵损失之和训练共享 CNN；优化器为 Adam，初始学习率为 0.001，L2 为 0.0001。标签 `0387` 对应 `[0,3,8,7]`，组合预测时始终使用字符串，保留开头的零。`128×40` 为宽×高，数组采用 NCHW 顺序。

预测入口 `CaptchaNetwork.predict()` **只接收图片像素**。生成器答案只用于训练监督或显示对比，文件名和正确答案不会输入预测网络。

## 数据与实验设计

`CaptchaGenerator` 用 Java2D 自动绘制数字，随机改变字体、大小、位置、角度、颜色以及干扰。使用三种 Java 逻辑字体：SansSerif、Monospaced、Serif；不同操作系统的实际字体可能有差别。

| 难度 | 干扰线 | 噪点 | 最大旋转 |
|---|---:|---:|---:|
| 简单 | 0 | 0 | ±3° |
| 中等 | 2 | 28 | ±9° |
| 困难 | 5 | 80 | ±17° |

先将全部 10,000 个四位数字字符串按固定种子打乱，分为 **8,000 个训练字符串、1,000 个验证字符串、1,000 个测试字符串**，然后才渲染图片。不同集合之间没有相同的完整字符串。训练时每轮绘制新图片，混合 20% 简单、60% 中等、20% 困难样本。

验证使用固定的 600 张中等难度图片，按验证集**整串准确率**保存最优模型；训练结束后，加载最优模型，在三个难度上各测试 1,000 张，生成：

- `reports/training.csv`：每轮平均 minibatch 损失、验证字符/整串准确率、耗时。
- `reports/evaluation.csv`：独立测试集三个难度的指标。
- `reports/*-predictions.csv`：逐张正确标签、预测和是否正确。
- `reports/*-examples.png`：固定抽样的 24 张图片，包含成功与失败情况。
- `models/training-info.txt`：已保存模型的训练参数和最佳轮次。

**字符准确率**按每个位置计分；**整串准确率**要求 4 位全对。两者不能混用。CSV 中的代码是四位字符串，用 Excel 打开时应将标签列按文本导入，避免前导零被隐藏。报告里的平均推理耗时为批量网络计算时间除以样本数，不包含图片生成，不能等同于单张端到端延迟。

窗口固定使用中等难度，只用于生成和识别。三个难度的批量评估通过 `TrainMain --evaluate` 或 `run.ps1 -Mode evaluate` 单独运行。

## 代码阅读顺序

| 文件 | 作用 |
|---|---|
| `CaptchaGenerator.java` | 生成验证码、划分字符串集合 |
| `ImagePreprocessor.java` | 统一缩放、灰度和归一化 |
| `CaptchaNetwork.java` | 搭建 CNN、保存/加载、四位预测 |
| `TrainingBatch.java` | 将图片和四组标签组成 minibatch |
| `TrainMain.java` | 训练循环、验证和最优模型选择 |
| `Evaluator.java` | 独立测试、统计和图片报告 |
| `Main.java` | 简单 Swing 展示窗口 |
| `SelfTest.java` | 数据、梯度、Softmax、模型保存/加载检查 |

在编辑器直接运行 `TrainMain.main()`，默认进行 12 轮、每轮 12,000 张训练，会覆盖当前模型和训练报告。命令行可以传入两个参数，例如 `12 10000`。演示时通常直接运行已训练模型，需要展示训练流程时可用 `2 2000`，但短训练效果不能代表完整实验。

## 当面演示建议

1. 运行 `Main.main()`，点击“生成验证码”和“识别”，演示几张图片。
2. 对比预测与正确答案，解释图片怎样转换为模型输入、为什么四个位置各有一个输出。
3. 打开 `reports/hard-examples.png`，展示成功和失败实例，讨论噪声与图像分布。
4. 展示 `reports/evaluation.csv`，区分字符准确率与整串准确率。
5. 打开 `CaptchaNetwork.java` 和 `TrainMain.java`，解释网络结构、损失、验证集选模型。

这是一个固定长度、指定风格的合成图片识别实验。尚未实现变长字符、字母、严重粘连识别、分割方法基线对比或跨字体独立测试。三个难度的合成测试结果不能推广为所有真实验证码的效果。

## 参考

- [DL4J 官方计算图文档：多输出网络](https://deeplearning4j.konduit.ai/en-1.0.0-m1.1/deeplearning4j/reference/computation-graph)
- [DL4J 官方示例目录（含 MultiDigitNumberRecognition）](https://github.com/deeplearning4j/deeplearning4j-examples/blob/master/dl4j-examples/README.md)

本项目代码独立编写；使用 DL4J/ND4J API，不包含对第三方网站的自动操作。
