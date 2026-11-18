package edu.captcha;

import org.deeplearning4j.nn.graph.ComputationGraph;
import org.nd4j.linalg.api.ndarray.INDArray;
import javax.imageio.ImageIO;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.List;
import java.util.function.Consumer;

public final class Evaluator {
    public record Result(String difficulty, int samples, int correctCharacters, int correctSequences,
                         double characterAccuracy, double sequenceAccuracy, double averageMs) {}
    private Evaluator() {}
    public static Result evaluate(ComputationGraph model, CaptchaGenerator.Split split,
            CaptchaGenerator.Difficulty difficulty, int count, long seed, Path reportDirectory) throws IOException {
        if (count <= 0) throw new IllegalArgumentException("Sample count must be positive");
        CaptchaGenerator generator = new CaptchaGenerator();
        Random random = new Random(seed);
        // Each code occurs once until the held-out pool is exhausted; independent renders thereafter.
        List<String> labels = new ArrayList<>(CaptchaGenerator.codes(split));
        Collections.shuffle(labels, random);
        List<String> rows = new ArrayList<>(); rows.add("index,expected,predicted,correct");
        List<CaptchaGenerator.Sample> examples = new ArrayList<>();
        List<String> guesses = new ArrayList<>();
        int correctCharacters = 0, correctSequences = 0;
        long predictionTime = 0;
        for (int offset = 0; offset < count; offset += 64) {
            int batchSize = Math.min(64, count - offset);
            List<CaptchaGenerator.Sample> samples = new ArrayList<>();
            for (int i = 0; i < batchSize; i++) samples.add(generator.render(labels.get((offset + i) % labels.size()), random, difficulty));
            try (INDArray input = ImagePreprocessor.batch(samples.stream().map(CaptchaGenerator.Sample::image).toList())) {
                long start = System.nanoTime();
                INDArray[] outputs = model.output(false, input);
                predictionTime += System.nanoTime() - start;
                try {
                    for (int i = 0; i < samples.size(); i++) {
                        CaptchaGenerator.Sample sample = samples.get(i);
                        String prediction = CaptchaNetwork.decode(CaptchaNetwork.probabilities(outputs, i));
                        boolean correct = prediction.equals(sample.label());
                        if (correct) correctSequences++;
                        for (int p = 0; p < 4; p++) if (prediction.charAt(p) == sample.label().charAt(p)) correctCharacters++;
                        rows.add((offset + i) + "," + sample.label() + "," + prediction + "," + correct);
                        // A fixed random sample grid includes both successes and failures.
                        if (examples.size() < 24) { examples.add(sample); guesses.add(prediction); }
                    }
                } finally { for (INDArray output : outputs) output.close(); }
            }
        }
        Result result = new Result(difficulty.name(), count, correctCharacters, correctSequences,
            correctCharacters / (count * 4.0), correctSequences / (double) count, predictionTime / 1e6 / count);
        if (reportDirectory != null) {
            Files.createDirectories(reportDirectory);
            String prefix = difficulty.name().toLowerCase(Locale.ROOT);
            Files.write(reportDirectory.resolve(prefix + "-predictions.csv"), rows, StandardCharsets.UTF_8);
            ImageIO.write(grid(examples, guesses), "png", reportDirectory.resolve(prefix + "-examples.png").toFile());
        }
        return result;
    }
    public static List<Result> report(ComputationGraph model, int samples, Path directory, Consumer<String> log) throws IOException {
        Files.createDirectories(directory);
        List<Result> results = new ArrayList<>();
        List<String> csv = new ArrayList<>();
        csv.add("difficulty,samples,correct_characters,correct_sequences,character_accuracy,sequence_accuracy,average_inference_ms");
        for (CaptchaGenerator.Difficulty difficulty : CaptchaGenerator.Difficulty.values()) {
            // Same test labels and seed across conditions, held out from training and validation.
            Result r = evaluate(model, CaptchaGenerator.Split.TEST, difficulty, samples, 20270301L, directory);
            results.add(r);
            csv.add(String.format(Locale.ROOT, "%s,%d,%d,%d,%.6f,%.6f,%.4f", r.difficulty(), r.samples(),
                r.correctCharacters(), r.correctSequences(), r.characterAccuracy(), r.sequenceAccuracy(), r.averageMs()));
            log.accept(String.format(Locale.ROOT, "%s: characters %.2f%%, full code %.2f%% (%d/%d)",
                r.difficulty(), r.characterAccuracy() * 100, r.sequenceAccuracy() * 100, r.correctSequences(), r.samples()));
        }
        Files.write(directory.resolve("evaluation.csv"), csv, StandardCharsets.UTF_8);
        return results;
    }
    private static BufferedImage grid(List<CaptchaGenerator.Sample> samples, List<String> guesses) {
        BufferedImage grid = new BufferedImage(4 * 240, 6 * 108, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = grid.createGraphics(); g.setColor(new Color(245, 247, 251)); g.fillRect(0, 0, grid.getWidth(), grid.getHeight());
        g.setFont(new Font(Font.MONOSPACED, Font.PLAIN, 14));
        for (int i = 0; i < samples.size(); i++) {
            int x = (i % 4) * 240 + 12, y = (i / 4) * 108 + 10;
            g.drawImage(samples.get(i).image(), x, y, 208, 65, null);
            g.setColor(samples.get(i).label().equals(guesses.get(i)) ? new Color(0, 120, 85) : new Color(190, 40, 40));
            g.drawString("True " + samples.get(i).label() + " / Pred " + guesses.get(i), x, y + 86);
        }
        g.dispose(); return grid;
    }
}
