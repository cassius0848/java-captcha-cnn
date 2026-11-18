package edu.captcha;

import org.deeplearning4j.nn.graph.ComputationGraph;
import javax.swing.*;
import java.awt.*;
import java.util.Random;

/** 编辑器直接运行这个 main 方法：一个图片、两个按钮、两行结果。 */
public final class Main extends JFrame {
    private final CaptchaGenerator generator = new CaptchaGenerator();
    private final Random random = new Random();
    private final JLabel picture = new JLabel();
    private final JLabel prediction = new JLabel("识别结果：—");
    private final JLabel answer = new JLabel("正确答案：识别后显示");
    private final JButton generateButton = new JButton("生成验证码");
    private final JButton recognizeButton = new JButton("识别");
    private CaptchaGenerator.Sample sample;
    private ComputationGraph model;

    public static void main(String[] args) throws Exception {
        RuntimeSetup.initialize();
        UIManager.setLookAndFeel(UIManager.getSystemLookAndFeelClassName());
        SwingUtilities.invokeLater(() -> new Main().setVisible(true));
    }

    public Main() {
        super("验证码识别");
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setLayout(new BorderLayout(5, 5));

        picture.setHorizontalAlignment(SwingConstants.CENTER);
        picture.setPreferredSize(new Dimension(360, 105));
        add(picture, BorderLayout.NORTH);

        JPanel buttons = new JPanel();
        buttons.add(generateButton);
        buttons.add(recognizeButton);
        add(buttons, BorderLayout.CENTER);

        JPanel results = new JPanel(new GridLayout(2, 1, 0, 4));
        results.setBorder(BorderFactory.createEmptyBorder(4, 25, 15, 15));
        results.add(prediction);
        results.add(answer);
        add(results, BorderLayout.SOUTH);

        generateButton.addActionListener(e -> generate());
        recognizeButton.addActionListener(e -> recognize());
        generate();
        recognizeButton.setEnabled(false);
        prediction.setText("正在加载模型……");

        // 加载和预测放在后台，避免窗口卡住。训练由 TrainMain 单独运行。
        new SwingWorker<ComputationGraph, Void>() {
            @Override protected ComputationGraph doInBackground() throws Exception {
                return CaptchaNetwork.load(CaptchaNetwork.DEFAULT_MODEL);
            }
            @Override protected void done() {
                try {
                    model = get();
                    recognizeButton.setEnabled(true);
                    prediction.setText("识别结果：—");
                } catch (Exception e) { showError(e); }
            }
        }.execute();

        pack();
        setResizable(false);
        setLocationRelativeTo(null);
    }

    private void generate() {
        sample = generator.next(random, CaptchaGenerator.Split.TEST, CaptchaGenerator.Difficulty.MEDIUM);
        picture.setIcon(new ImageIcon(sample.image().getScaledInstance(256, 80, Image.SCALE_SMOOTH)));
        prediction.setText("识别结果：—");
        answer.setText("正确答案：识别后显示");
    }

    private void recognize() {
        generateButton.setEnabled(false);
        recognizeButton.setEnabled(false);
        prediction.setText("正在识别……");
        CaptchaGenerator.Sample current = sample;
        new SwingWorker<CaptchaNetwork.Prediction, Void>() {
            @Override protected CaptchaNetwork.Prediction doInBackground() {
                // 网络只接收图片；正确答案在预测完成后才用于对比。
                return CaptchaNetwork.predict(model, current.image());
            }
            @Override protected void done() {
                try {
                    String text = get().text();
                    prediction.setText("识别结果：" + text);
                    answer.setText("正确答案：" + current.label() + (text.equals(current.label()) ? "（正确）" : "（错误）"));
                } catch (Exception e) { showError(e); }
                finally { generateButton.setEnabled(true); recognizeButton.setEnabled(model != null); }
            }
        }.execute();
    }

    private void showError(Exception e) {
        Throwable cause = e.getCause() == null ? e : e.getCause();
        prediction.setText("运行失败，请查看错误提示");
        JOptionPane.showMessageDialog(this, cause.getMessage(), "错误", JOptionPane.ERROR_MESSAGE);
    }
}
