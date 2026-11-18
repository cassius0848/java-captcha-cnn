package edu.captcha;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.util.List;

/** Training and prediction use exactly the same normalization and NCHW layout. */
public final class ImagePreprocessor {
    private ImagePreprocessor() {}
    public static BufferedImage resize(BufferedImage image) {
        BufferedImage result = new BufferedImage(CaptchaGenerator.WIDTH, CaptchaGenerator.HEIGHT, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = result.createGraphics();
        g.setColor(Color.WHITE); g.fillRect(0, 0, result.getWidth(), result.getHeight());
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.drawImage(image, 0, 0, result.getWidth(), result.getHeight(), null); g.dispose();
        return result;
    }
    public static float[] pixels(BufferedImage input) {
        BufferedImage image = resize(input);
        float[] values = new float[CaptchaGenerator.WIDTH * CaptchaGenerator.HEIGHT];
        for (int y = 0, n = 0; y < image.getHeight(); y++) {
            for (int x = 0; x < image.getWidth(); x++, n++) {
                int rgb = image.getRGB(x, y);
                double gray = 0.299 * ((rgb >> 16) & 255) + 0.587 * ((rgb >> 8) & 255) + 0.114 * (rgb & 255);
                values[n] = (float) (1.0 - gray / 255.0); // light background near 0, dark character near 1
            }
        }
        return values;
    }
    public static BufferedImage preview(BufferedImage input) {
        float[] values = pixels(input);
        BufferedImage result = new BufferedImage(CaptchaGenerator.WIDTH, CaptchaGenerator.HEIGHT, BufferedImage.TYPE_INT_RGB);
        for (int y = 0, i = 0; y < result.getHeight(); y++) for (int x = 0; x < result.getWidth(); x++, i++) {
            int v = Math.round(values[i] * 255); result.setRGB(x, y, new Color(v, v, v).getRGB());
        }
        return result;
    }
    public static INDArray batch(List<BufferedImage> images) {
        int length = CaptchaGenerator.WIDTH * CaptchaGenerator.HEIGHT;
        float[] all = new float[images.size() * length];
        for (int i = 0; i < images.size(); i++) System.arraycopy(pixels(images.get(i)), 0, all, i * length, length);
        return Nd4j.create(all, new long[]{images.size(), 1, CaptchaGenerator.HEIGHT, CaptchaGenerator.WIDTH}, 'c');
    }
}
