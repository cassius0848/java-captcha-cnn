# 本次实际运行记录

- 环境：Windows x86_64、JDK 21.0.8、Maven 3.9.15、DL4J/ND4J 1.0.0-M2.1，CPU 后端。
- Maven：`mvn -B package dependency:build-classpath -Dmdep.outputFile=target/classpath.txt` 构建成功。
- 集成检查：运行 `edu.captcha.SelfTest`，全部检查通过。Maven 的测试阶段没有 JUnit 用例，集成检查通过独立 Java 入口执行。
- 集成检查涵盖：字符串划分互斥、前导零、可复现图片、输入范围、真实 CNN 反向传播更新参数、四组概率归一化、模型保存/加载一致性。
- 训练：运行 `edu.captcha.TrainMain 12 10000`，12 轮完成，按验证集整串准确率保存第 7 轮模型。
- 测试：加载该模型，三个难度各 1,000 张，完整结果见 `evaluation.csv` 和 `*-predictions.csv`。
- GUI：按展示需求简化为一张图片、两个按钮、两行结果。复杂桌面界面已移除；核心训练和预测模型保持一致。
- 简化后的窗口已通过应用内部 Swing 集成检查：加载训练模型、点击“识别”得到四位预测和正确答案、点击“生成验证码”后清空旧结果。一次实测图片为 `9104`，预测为 `9104`。`gui-preview.png` 为该次窗口渲染预览。

`models/training-info.txt` 记录了模型训练配置。`model-sha256.txt` 将本次报告对应到确切的模型文件。
