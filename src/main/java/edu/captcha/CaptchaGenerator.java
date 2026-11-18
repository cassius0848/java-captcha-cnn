package edu.captcha;

import java.awt.*;
import java.awt.geom.AffineTransform;
import java.awt.image.BufferedImage;
import java.util.*;
import java.util.List;

/** Java2D generates both the input image and its label; no network data is required. */
public final class CaptchaGenerator {
    public static final int WIDTH = 128, HEIGHT = 40, DIGITS = 4;
    public enum Difficulty {
        EASY("简单", 0, 0, 3), MEDIUM("中等", 2, 28, 9), HARD("困难", 5, 80, 17);
        public final String title;
        final int lines, dots, angle;
        Difficulty(String title, int lines, int dots, int angle) {
            this.title = title; this.lines = lines; this.dots = dots; this.angle = angle;
        }
        @Override public String toString() { return title; }
    }
    public enum Split { TRAIN, VALIDATION, TEST }
    public record Sample(BufferedImage image, String label) {}
    private static final String[] FONTS = {Font.SANS_SERIF, Font.MONOSPACED, Font.SERIF};
    private static final EnumMap<Split, List<String>> POOLS = new EnumMap<>(Split.class);
    static {
        List<String> codes = new ArrayList<>();
        for (int i = 0; i < 10_000; i++) codes.add(String.format(Locale.ROOT, "%04d", i));
        Collections.shuffle(codes, new Random(20261118));
        // Split by the ENTIRE label before rendering: no code appears in two splits.
        POOLS.put(Split.TRAIN, List.copyOf(codes.subList(0, 8000)));
        POOLS.put(Split.VALIDATION, List.copyOf(codes.subList(8000, 9000)));
        POOLS.put(Split.TEST, List.copyOf(codes.subList(9000, 10000)));
    }
    public static List<String> codes(Split split) { return POOLS.get(split); }
    public Sample next(Random random, Split split, Difficulty difficulty) {
        List<String> codes = POOLS.get(split);
        return render(codes.get(random.nextInt(codes.size())), random, difficulty);
    }
    public Sample render(String label, Random random, Difficulty difficulty) {
        if (!label.matches("[0-9]{4}")) throw new IllegalArgumentException("Label must contain four digits");
        BufferedImage image = new BufferedImage(WIDTH, HEIGHT, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = image.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setColor(new Color(242 + random.nextInt(14), 242 + random.nextInt(14), 242 + random.nextInt(14)));
        g.fillRect(0, 0, WIDTH, HEIGHT);
        for (int i = 0; i < DIGITS; i++) {
            g.setFont(new Font(FONTS[random.nextInt(FONTS.length)], Font.BOLD, 27 + random.nextInt(5)));
            g.setColor(new Color(random.nextInt(90), random.nextInt(90), random.nextInt(90)));
            int x = 8 + i * 30 + random.nextInt(5) - 2;
            int y = 31 + random.nextInt(5) - 2;
            AffineTransform original = g.getTransform();
            double angle = Math.toRadians((random.nextDouble() * 2 - 1) * difficulty.angle);
            g.rotate(angle, x + 9, y - 12);
            g.drawString(label.substring(i, i + 1), x, y);
            g.setTransform(original);
        }
        // Interference is independent of the label.
        g.setStroke(new BasicStroke(1f));
        for (int i = 0; i < difficulty.lines; i++) {
            g.setColor(new Color(110 + random.nextInt(100), 110 + random.nextInt(100), 110 + random.nextInt(100)));
            g.drawLine(random.nextInt(WIDTH), random.nextInt(HEIGHT), random.nextInt(WIDTH), random.nextInt(HEIGHT));
        }
        for (int i = 0; i < difficulty.dots; i++) {
            g.setColor(new Color(random.nextInt(210), random.nextInt(210), random.nextInt(210)));
            g.fillRect(random.nextInt(WIDTH), random.nextInt(HEIGHT), 1, 1);
        }
        g.dispose();
        return new Sample(image, label);
    }
}
