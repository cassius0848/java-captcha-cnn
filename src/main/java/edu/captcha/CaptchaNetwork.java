package edu.captcha;

import org.deeplearning4j.nn.conf.*;
import org.deeplearning4j.nn.conf.inputs.InputType;
import org.deeplearning4j.nn.conf.layers.*;
import org.deeplearning4j.nn.graph.ComputationGraph;
import org.deeplearning4j.nn.weights.WeightInit;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.*;
import java.util.List;

public final class CaptchaNetwork {
    public static final Path DEFAULT_MODEL = Path.of("models", "captcha-cnn.zip");
    public record Prediction(String text, double[][] probabilities, double milliseconds) {}
    private CaptchaNetwork() {}
    public static ComputationGraph create(long seed) {
        ComputationGraphConfiguration.GraphBuilder b = new NeuralNetConfiguration.Builder()
            .seed(seed).weightInit(WeightInit.RELU).updater(new Adam(0.001)).l2(0.0001)
            .convolutionMode(ConvolutionMode.Same).graphBuilder()
            .addInputs("image")
            .setInputTypes(InputType.convolutional(CaptchaGenerator.HEIGHT, CaptchaGenerator.WIDTH, 1))
            .addLayer("conv1", new ConvolutionLayer.Builder(3, 3).nIn(1).nOut(8).activation(Activation.RELU).build(), "image")
            .addLayer("pool1", new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX).kernelSize(2, 2).stride(2, 2).build(), "conv1")
            .addLayer("conv2", new ConvolutionLayer.Builder(3, 3).nOut(16).activation(Activation.RELU).build(), "pool1")
            .addLayer("pool2", new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX).kernelSize(2, 2).stride(2, 2).build(), "conv2")
            .addLayer("conv3", new ConvolutionLayer.Builder(3, 3).nOut(24).activation(Activation.RELU).build(), "pool2")
            .addLayer("pool3", new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX).kernelSize(2, 2).stride(2, 2).build(), "conv3")
            .addLayer("shared", new DenseLayer.Builder().nOut(192).activation(Activation.RELU).build(), "pool3");
        String[] outputs = new String[4];
        for (int i = 0; i < 4; i++) {
            outputs[i] = "digit" + i;
            b.addLayer(outputs[i], new OutputLayer.Builder(LossFunctions.LossFunction.MCXENT)
                .nOut(10).weightInit(WeightInit.XAVIER).activation(Activation.SOFTMAX).build(), "shared");
        }
        ComputationGraph graph = new ComputationGraph(b.setOutputs(outputs).build());
        graph.init(); return graph;
    }
    public static ComputationGraph load(Path path) throws IOException {
        if (!Files.isRegularFile(path)) throw new IOException("没有找到模型：" + path + "。请先运行 TrainMain。");
        return ComputationGraph.load(path.toFile(), true);
    }
    public static void save(ComputationGraph graph, Path path) throws IOException {
        Files.createDirectories(path.toAbsolutePath().getParent());
        Path temporary = path.resolveSibling(path.getFileName() + ".tmp");
        graph.save(temporary.toFile(), true);
        Files.move(temporary, path, StandardCopyOption.REPLACE_EXISTING);
    }
    /** Only pixels enter this method. Filename, generator label and UI truth are never inputs. */
    public static synchronized Prediction predict(ComputationGraph graph, BufferedImage image) {
        long start = System.nanoTime();
        try (INDArray input = ImagePreprocessor.batch(List.of(image))) {
            INDArray[] outputs = graph.output(false, input);
            try {
                double[][] probabilities = probabilities(outputs, 0);
                return new Prediction(decode(probabilities), probabilities, (System.nanoTime() - start) / 1e6);
            } finally { for (INDArray output : outputs) output.close(); }
        }
    }
    public static double[][] probabilities(INDArray[] outputs, int row) {
        double[][] probabilities = new double[4][10];
        for (int p = 0; p < 4; p++) for (int d = 0; d < 10; d++) probabilities[p][d] = outputs[p].getDouble(row, d);
        return probabilities;
    }
    public static String decode(double[][] probabilities) {
        StringBuilder text = new StringBuilder();
        for (double[] position : probabilities) {
            int best = 0;
            for (int d = 1; d < 10; d++) if (position[d] > position[best]) best = d;
            text.append(best);
        }
        return text.toString();
    }
}
