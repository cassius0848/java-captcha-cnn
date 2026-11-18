package edu.captcha;

import java.nio.file.*;

final class RuntimeSetup {
    private RuntimeSetup() {}
    static void initialize() throws java.io.IOException {
        // IDE launchers sometimes use the parent folder. Locate the project without hardcoded paths.
        Path current = Path.of("").toAbsolutePath();
        if (!Files.exists(current.resolve("pom.xml"))) {
            throw new java.io.IOException("请将 IDE 的 Working directory 设置为本项目根目录（含 pom.xml 的文件夹）。");
        }
        Path cache = current.resolve("target/native-cache"); Files.createDirectories(cache);
        System.setProperty("org.bytedeco.javacpp.cachedir", cache.toString());
        System.setProperty("org.bytedeco.openblas.numthreads", "4");
        System.setProperty("org.nd4j.linalg.cpu.nativecpu.CpuBackend.threads", "4");
    }
}
