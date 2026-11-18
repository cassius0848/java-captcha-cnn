package edu.captcha;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.MultiDataSet;
import org.nd4j.linalg.factory.Nd4j;
import java.util.*;

/** Owns native arrays for one minibatch; releases them after fitting. */
final class TrainingBatch implements AutoCloseable {
    final MultiDataSet data;
    TrainingBatch(int size, Random random) {
        CaptchaGenerator generator = new CaptchaGenerator();
        List<CaptchaGenerator.Sample> samples = new ArrayList<>();
        for (int i = 0; i < size; i++) {
            int r = random.nextInt(10);
            CaptchaGenerator.Difficulty difficulty = r < 2 ? CaptchaGenerator.Difficulty.EASY
                : r < 8 ? CaptchaGenerator.Difficulty.MEDIUM : CaptchaGenerator.Difficulty.HARD;
            samples.add(generator.next(random, CaptchaGenerator.Split.TRAIN, difficulty));
        }
        INDArray input = ImagePreprocessor.batch(samples.stream().map(CaptchaGenerator.Sample::image).toList());
        INDArray[] labels = new INDArray[4];
        for (int p = 0; p < 4; p++) {
            labels[p] = Nd4j.zeros(DataType.FLOAT, size, 10);
            for (int i = 0; i < size; i++) labels[p].putScalar(i, samples.get(i).label().charAt(p) - '0', 1f);
        }
        data = new MultiDataSet(new INDArray[]{input}, labels);
    }
    @Override public void close() {
        for (INDArray array : data.getFeatures()) array.close();
        for (INDArray array : data.getLabels()) array.close();
    }
}
