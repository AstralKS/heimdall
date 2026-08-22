plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.dristi.examwatch"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.dristi.examwatch"
        minSdk = 26
        targetSdk = 34
        versionCode = 1
        versionName = "0.1-poc"
        // No instrumentation tests in this PoC; leaving the runner out keeps the
        // dependency list honest about what is actually exercised.
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
        }
        release {
            // The PoC is only ever built as a debug APK for sideloading. Release is
            // left unminified because R8 would need keep-rules for ONNX Runtime's
            // JNI-reachable classes, and an unverified shrink config is a worse
            // failure mode than a slightly larger APK.
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    buildFeatures {
        viewBinding = true
    }

    androidResources {
        // CRITICAL: do not let AAPT deflate the models. Compressed assets cannot be
        // read with a zero-copy mmap and, more importantly, .onnx files are already
        // near-incompressible so compressing them only costs install-time CPU.
        noCompress += listOf("onnx", "ort")
    }

    compileOptions {
        // AGP 8.5 itself requires JDK 17 to RUN; these two lines are about the
        // bytecode level of this module's own classes.
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    packaging {
        resources {
            excludes += setOf("META-INF/DEPENDENCIES", "META-INF/LICENSE*", "META-INF/NOTICE*")
        }
    }
}

// CameraX version is repeated across four artifacts, so pin it once.
val cameraxVersion = "1.3.4"

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.activity:activity-ktx:1.9.0")
    implementation("androidx.constraintlayout:constraintlayout:2.1.4")
    implementation("com.google.android.material:material:1.12.0")

    // Lifecycle 2.7.0 rather than 2.8.x on purpose: the 2.8.x line drags a Compose
    // runtime constraint into the resolution graph, which is pure risk for a
    // View-based app.
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.7.0")

    // CameraX: core + camera2 backend + lifecycle binding + PreviewView.
    implementation("androidx.camera:camera-core:$cameraxVersion")
    implementation("androidx.camera:camera-camera2:$cameraxVersion")
    implementation("androidx.camera:camera-lifecycle:$cameraxVersion")
    implementation("androidx.camera:camera-view:$cameraxVersion")

    // ONNX Runtime for Android. The plain `onnxruntime-android` AAR is the "full"
    // mobile package and ships the NNAPI execution provider, so no extra artifact
    // is needed for OnnxPoseEngine's addNnapi() call.
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.18.0")
}
