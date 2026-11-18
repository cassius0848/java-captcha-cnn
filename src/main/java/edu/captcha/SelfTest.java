package edu.captcha;

import org.deeplearning4j.nn.graph.ComputationGraph;
import org.nd4j.linalg.api.ndarray.INDArray;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.nio.file.*;
import java.util.*;

/** Dependency-free integration checks: run SelfTest.main(), assertions are always enabled here. */
public final class SelfTest {
    public static void main(String[] args) throws Exception {
        RuntimeSetup.initialize();
        Set<String> codes = new HashSet<>();
        for (CaptchaGenerator.Split split : CaptchaGenerator.Split.values()) for (String code : CaptchaGenerator.codes(split))
            check(codes.add(code), "Training/validation/test labels must be disjoint");
        check(codes.size() == 10000, "Split must cover all four-digit strings");
        double[][] probabilities = new double[4][10];
        for (int i = 0; i < 4; i++) probabilities[i][new int[]{0, 3, 8, 7}[i]] = 1;
        check(CaptchaNetwork.decode(probabilities).equals("0387"), "Decoder must preserve leading zeros");
        CaptchaGenerator generator = new CaptchaGenerator();
        BufferedImage a = generator.render("0387", new Random(42), CaptchaGenerator.Difficulty.MEDIUM).image();
        BufferedImage b = generator.render("0387", new Random(42), CaptchaGenerator.Difficulty.MEDIUM).image();
        check(Arrays.equals(ImagePreprocessor.pixels(a), ImagePreprocessor.pixels(b)), "Seeded image generation must be reproducible");
        float[] pixels = ImagePreprocessor.pixels(a);
        check(pixels.length == 128 * 40, "Unexpected input size");
        for (float value : pixels) check(value >= -1e-6 && value <= 1.000001, "Pixels must lie in [0,1]");
        BufferedImage blank = new BufferedImage(128, 40, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = blank.createGraphics(); g.setColor(Color.WHITE); g.fillRect(0, 0, 128, 40); g.dispose();
        for (float value : ImagePreprocessor.pixels(blank)) check(Math.abs(value) < 1e-6, "White normalization failed");
        System.out.println("PASS: disjoint splits, leading zeros, seeded generation, preprocessing");
        ComputationGraph model = CaptchaNetwork.create(42);
        try (INDArray before = model.params().dup(); TrainingBatch batch = new TrainingBatch(4, new Random(9))) {
            model.fit(batch.data);
            check(Double.isFinite(model.score()), "Training loss must be finite");
            check(!before.equals(model.params()), "Backpropagation must update model parameters");
        }
        CaptchaNetwork.Prediction prediction = CaptchaNetwork.predict(model, a);
        for (double[] position : prediction.probabilities()) {
            check(Math.abs(Arrays.stream(position).sum() - 1) < 1e-4, "Each output must be a separate normalized distribution");
        }
        Path modelFile = Path.of("target", "self-test-model.zip");
        CaptchaNetwork.save(model, modelFile);
        CaptchaNetwork.Prediction restored = CaptchaNetwork.predict(CaptchaNetwork.load(modelFile), a);
        check(prediction.text().equals(restored.text()), "Saved/reloaded predictions differ");
        for (int p = 0; p < 4; p++) for (int d = 0; d < 10; d++)
            check(Math.abs(prediction.probabilities()[p][d] - restored.probabilities()[p][d]) < 1e-6, "Model round-trip changed probabilities");
        System.out.println("PASS: native CNN training, gradients, four outputs, model save/load, real image inference");
        System.out.println("ALL CHECKS PASSED; parameters=" + model.numParams());
    }
    private static void check(boolean condition, String message) { if (!condition) throw new AssertionError(message); }
}
