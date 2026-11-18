package edu.captcha;

import org.deeplearning4j.nn.graph.ComputationGraph;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.function.Consumer;

/** Run this class in your IDE to train. Run Main to open the demonstration window. */
public final class TrainMain {
    public record Config(int epochs, int samplesPerEpoch, int batchSize, int validationSamples, long seed) {
        public Config {
            if (epochs < 1 || samplesPerEpoch < 1 || batchSize < 1 || validationSamples < 1)
                throw new IllegalArgumentException("All training counts must be positive");
        }
    }
    public static void main(String[] args) throws Exception {
        RuntimeSetup.initialize();
        if (args.length > 0 && args[0].equals("--evaluate")) {
            ComputationGraph model = CaptchaNetwork.load(CaptchaNetwork.DEFAULT_MODEL);
            Evaluator.report(model, args.length > 1 ? Integer.parseInt(args[1]) : 1000, Path.of("reports"), System.out::println);
            return;
        }
        Config config = new Config(args.length > 0 ? Integer.parseInt(args[0]) : 12,
            args.length > 1 ? Integer.parseInt(args[1]) : 12000, 64, 600, 20261118L);
        train(config, CaptchaNetwork.DEFAULT_MODEL, System.out::println);
        // Only the validation set selects a checkpoint; test set is evaluated once afterwards.
        Evaluator.report(CaptchaNetwork.load(CaptchaNetwork.DEFAULT_MODEL), 1000, Path.of("reports"), System.out::println);
    }
    public static void train(Config config, Path output, Consumer<String> log) throws IOException {
        ComputationGraph model = CaptchaNetwork.create(config.seed());
        log.accept(model.summary());
        Path reports = output.toAbsolutePath().getParent().getParent().resolve("reports");
        Files.createDirectories(reports);
        List<String> history = new ArrayList<>();
        history.add("epoch,mean_batch_loss,validation_character_accuracy,validation_sequence_accuracy,seconds");
        double best = -1;
        for (int epoch = 1; epoch <= config.epochs(); epoch++) {
            long start = System.nanoTime();
            Random random = new Random(config.seed() + epoch * 104729L);
            double loss = 0; int batches = 0;
            for (int offset = 0; offset < config.samplesPerEpoch(); offset += config.batchSize()) {
                if (Thread.currentThread().isInterrupted()) throw new IOException("Training interrupted");
                try (TrainingBatch batch = new TrainingBatch(Math.min(config.batchSize(), config.samplesPerEpoch() - offset), random)) {
                    model.fit(batch.data); loss += model.score(); batches++;
                }
                if (batches % 40 == 0) log.accept("Epoch " + epoch + "/" + config.epochs() + ": " + Math.min(offset + config.batchSize(), config.samplesPerEpoch()) + "/" + config.samplesPerEpoch());
            }
            Evaluator.Result validation = Evaluator.evaluate(model, CaptchaGenerator.Split.VALIDATION,
                CaptchaGenerator.Difficulty.MEDIUM, config.validationSamples(), 830217L, null);
            double seconds = (System.nanoTime() - start) / 1e9;
            history.add(String.format(Locale.ROOT, "%d,%.6f,%.6f,%.6f,%.3f", epoch, loss / batches,
                validation.characterAccuracy(), validation.sequenceAccuracy(), seconds));
            Files.write(reports.resolve("training.csv"), history, StandardCharsets.UTF_8);
            log.accept(String.format(Locale.ROOT, "Epoch %d/%d | loss %.4f | val char %.2f%% | val full %.2f%% | %.1fs",
                epoch, config.epochs(), loss / batches, validation.characterAccuracy() * 100, validation.sequenceAccuracy() * 100, seconds));
            if (validation.sequenceAccuracy() > best) {
                best = validation.sequenceAccuracy(); CaptchaNetwork.save(model, output);
                log.accept("Saved best validation checkpoint: " + output);
                Files.writeString(output.resolveSibling("training-info.txt"),
                    "seed=" + config.seed() + "\nbestEpoch=" + epoch + "\nbestValidationSequenceAccuracy=" + best
                    + "\nsamplesPerEpoch=" + config.samplesPerEpoch() + "\nbatchSize=" + config.batchSize()
                    + "\nvalidationSamples=" + config.validationSamples() + "\ntrainingMixture=20% easy,60% medium,20% hard\n"
                    + "split=8000 training codes,1000 validation codes,1000 test codes; seed 20261118\n",
                    StandardCharsets.UTF_8);
            }
        }
        log.accept("Training complete. Best validation full-code accuracy: " + String.format(Locale.ROOT, "%.2f%%", best * 100));
    }
}
