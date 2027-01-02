plugins {
    application
    java
}

application {
    mainClass.set(providers.gradleProperty("exampleMainClass").getOrElse("VersionTest"))
}

repositories {
    mavenCentral()
    providers.gradleProperty("mavenRepoPath").orNull?.let { localRepoPath ->
        maven(url = uri(file(localRepoPath)))
    }
    maven(url = "https://jitpack.io")
}

val osName = System.getProperty("os.name").lowercase()
val osArch = System.getProperty("os.arch").lowercase()
val detectedClassifier = when {
    osName.contains("win") -> when {
        osArch.contains("aarch64") || osArch.contains("arm64") -> "win-arm64"
        osArch.startsWith("x86") -> "win-x86"
        else -> "win-x64"
    }
    osName.contains("mac") -> if (osArch.contains("aarch64") || osArch.contains("arm64")) "osx-aarch64" else "osx-x64"
    osName.contains("linux") -> if (osArch.contains("aarch64") || osArch.contains("arm64")) "linux-aarch64" else "linux-x64"
    else -> throw GradleException("Unsupported OS: $osName, Arch: $osArch")
}
val nativeClassifier = providers.gradleProperty("nativeClassifier").getOrElse(detectedClassifier)

dependencies {
    implementation("com.github.k2-fsa.sherpa-onnx:sherpa-onnx-jvm:v2.0.4")
    implementation("com.github.k2-fsa.sherpa-onnx:sherpa-onnx-native-lib-$nativeClassifier:v2.0.4")
    implementation("com.github.csukuangfj.piper-phonemize:piper-phonemize-jvm:v1.6.2")
    runtimeOnly("com.github.csukuangfj.piper-phonemize:piper-phonemize-native-lib-$nativeClassifier:v1.6.2")
}

java {
    sourceCompatibility = JavaVersion.VERSION_1_8
    targetCompatibility = JavaVersion.VERSION_1_8
}

sourceSets {
    main {
        java.setSrcDirs(listOf("../src/main/java"))
    }
}

tasks.jar {
    manifest {
        attributes("Main-Class" to application.mainClass.get())
    }
    duplicatesStrategy = DuplicatesStrategy.EXCLUDE
    from(configurations.runtimeClasspath.get().map { if (it.isDirectory) it else zipTree(it) })
}

tasks.run {
    workingDir = rootProject.projectDir.parentFile
}
