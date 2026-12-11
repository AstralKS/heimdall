# BUILD.md — building and sideloading the Heimdall ExamWatch APK

Everything below uses the toolchain **as actually installed and verified on the
original build machine**. A minimal probe project built `app-debug.apk` successfully
with this toolchain layout. SDK, Gradle, and checkout locations are written under
`<tools-root>` —
the local parent folder that held the SDK/Gradle installs and the checkout side by
side (e.g. `<tools-root>/android-sdk`, `<tools-root>/cvsample2-main/android`).
Substitute your real paths for every `<tools-root>` before running a command;
never paste it literally. `cvsample2-main` below is the original checkout folder
name — substitute your own checkout folder (e.g. `heimdall`).

---

## 0. Version trio

These three must be mutually compatible or the build dies before compiling any Kotlin.
A mismatched trio is the single most common Android build failure.

| component | version | constraint |
|---|---|---|
| Gradle | **8.7** | AGP 8.5.x requires ≥ 8.7 |
| Android Gradle Plugin | **8.5.2** | requires Gradle ≥ 8.7 **and JDK 17** |
| Kotlin (`kotlin-android`) | **1.9.24** | supports AGP 8.5.x |

`compileSdk 34`, `targetSdk 34`, `minSdk 26`, JVM target 17.

Kotlin 1.9.24 + ViewBinding is chosen over Kotlin 2.x + Compose on purpose: there is no
Compose-compiler-to-Kotlin version coupling to get wrong, which removes the most common
cause of a broken first build.

---

## 1. Installed toolchain paths (versions verified; locations under `<tools-root>`)

```
JDK 17 (aarch64)   C:/Program Files/Microsoft/jdk-17.0.20.101-hotspot
Android SDK        <tools-root>/android-sdk
Gradle 8.7         <tools-root>/tools-gradle/gradle-8.7/bin/gradle.bat
```

SDK packages already installed, licences already accepted:

```
platform-tools
platforms;android-34
build-tools;34.0.0
```

If you ever need to reinstall them:

```bash
"<tools-root>/android-sdk/cmdline-tools/latest/bin/sdkmanager.bat" \
  --sdk_root="<tools-root>/android-sdk" \
  "platform-tools" "platforms;android-34" "build-tools;34.0.0"

"<tools-root>/android-sdk/cmdline-tools/latest/bin/sdkmanager.bat" \
  --sdk_root="<tools-root>/android-sdk" --licenses
```

---

## 2. `local.properties`

Create `android/local.properties` (gitignored, so a fresh clone will not contain it)
with your real, substituted SDK path:

```properties
sdk.dir=<tools-root>/android-sdk
```

> **Use FORWARD slashes.** This was a real failure on this machine. Java's `.properties`
> parser treats `\` as an escape character, so `C:\Users\...` silently becomes
> `C:Users...` and the build fails at `:app:compileDebugJavaWithJavac` with
> `IOException: The filename, directory name, or volume label syntax is incorrect`.
> Forward slashes work fine on Windows and sidestep the whole problem.
> (The escaped form `C\:\\Users\\...` also works, but is easy to get wrong.)

---

## 3. Build a debug APK

There is **no `gradlew` wrapper jar** in this project (a binary jar cannot be authored as
text), so invoke the standalone Gradle 8.7 directly. `gradle/wrapper/gradle-wrapper.properties`
is present and pins 8.7, so generating the wrapper later will match.

### Git Bash

```bash
export JAVA_HOME="C:/Program Files/Microsoft/jdk-17.0.20.101-hotspot"
cd "<tools-root>/cvsample2-main/android"
"<tools-root>/tools-gradle/gradle-8.7/bin/gradle.bat" assembleDebug
```

### cmd.exe

```bat
set JAVA_HOME=C:\Program Files\Microsoft\jdk-17.0.20.101-hotspot
cd /d "<tools-root>\cvsample2-main\android"
"<tools-root>\tools-gradle\gradle-8.7\bin\gradle.bat" assembleDebug
```

### PowerShell

```powershell
$env:JAVA_HOME = "C:\Program Files\Microsoft\jdk-17.0.20.101-hotspot"
cd "<tools-root>\cvsample2-main\android"
& "<tools-root>\tools-gradle\gradle-8.7\bin\gradle.bat" assembleDebug
```

Useful variants:

```bash
# first build, or when something looks stale
... assembleDebug --no-daemon

# full stack traces + reasons for a failure
... assembleDebug --stacktrace --info

# just check configuration resolves, without compiling
... tasks
```

### Output

```
android/app/build/outputs/apk/debug/app-debug.apk
```

Expect a **large** APK (~80–90 MB): `assets/` holds five `.onnx` files totalling ~76 MB,
and `androidResources { noCompress += listOf("onnx", "ort") }` deliberately stores them
uncompressed. To slim it down, delete the models you are not using —
`rtmpose_s_256x192_body17.onnx`, `yolo11n_320.onnx` and `yolo11n_640.onnx` are all unused
by default (see `MODELS.md`).

---

## 4. Install on a phone

### With `adb`

```bash
ADB="<tools-root>/android-sdk/platform-tools/adb.exe"

"$ADB" devices                      # confirm the phone shows as `device`, not `unauthorized`
"$ADB" install -r "<tools-root>/cvsample2-main/android/app/build/outputs/apk/debug/app-debug.apk"
```

On the phone first: **Settings → About phone → tap Build number 7×** to unlock Developer
options, then **Developer options → USB debugging = on**, plug in over USB, and accept the
"Allow USB debugging?" prompt. If `adb devices` shows `unauthorized`, the prompt was not
accepted — run `"$ADB" kill-server` and replug.

Watch the app's logs:

```bash
"$ADB" logcat -s ExamWatch:V OnnxPoseEngine:V AndroidRuntime:E
```

Uninstall:

```bash
"$ADB" uninstall com.dristi.examwatch
```

### Without `adb` (file transfer)

1. Copy `app-debug.apk` to the phone — USB MTP, Google Drive, or email it to yourself.
2. On the phone, open **Files**, find the APK, tap it.
3. Android will block it: allow **"Install unknown apps"** for whichever app you are
   installing *from* (Files / Chrome / Drive) when prompted.
4. Tap **Install**, then **Open**.
5. Grant the **camera** permission when the app asks. If you deny it, the app shows an
   explanatory panel with a retry button rather than crashing.

---

## 5. Tuning knobs, if the demo is too slow

All in `app/src/main/java/com/dristi/examwatch/infer/ModelSpec.kt`:

| constant | default | effect |
|---|---|---|
| `MAX_PERSONS` | 4 | Pose cost is **linear** in this — biggest single lever |
| `PREFERRED_POSE` | `rtmpose_t` | `rtmpose_s` is ~1.6× slower, more accurate |
| `DET_INPUT_FALLBACK` | 320 | Only used if the detector has dynamic input axes; the shipped YOLOX is fixed at 416 |
| `TRY_NNAPI` | `true` | See below |
| `ORT_THREADS` | 4 | ORT intra-op threads |

**About NNAPI.** The app tries the NNAPI execution provider first and falls back to CPU.
The fallback is not just an error path: on a lot of hardware NNAPI accepts the graph but
silently partitions most operators back to CPU, and the resulting cross-boundary copies
make it *slower* than ORT's own CPU kernels. Which provider was used is logged at load
time under tag `OnnxPoseEngine`. If the on-screen latency looks bad, set
`TRY_NNAPI = false` and compare — the on-screen FPS/latency HUD is there precisely so you
can measure this rather than guess.

The HUD's FPS is measured end-to-end from inter-frame intervals (EMA-smoothed), *including*
dropped frames — not `1000 / inference_ms`. That is the honest number for a real-time claim.

---

## 6. Regenerating the Gradle wrapper (optional)

Once a Gradle install is on `PATH`, this project can get standard `gradlew` scripts:

```bash
cd "<tools-root>/cvsample2-main/android"
"<tools-root>/tools-gradle/gradle-8.7/bin/gradle.bat" wrapper --gradle-version 8.7
```

That writes `gradlew`, `gradlew.bat` and `gradle/wrapper/gradle-wrapper.jar`, after which
`./gradlew assembleDebug` works and step 3 can use it instead.

> Note: `curl` on this machine hits TLS failures against `services.gradle.org` and
> `github.com` (`dl.google.com` is fine), so do not try to fetch the wrapper jar with
> `curl`. Use the command above, or Python `urllib`.

---

## 7. Troubleshooting

| symptom | cause |
|---|---|
| `IOException: The filename, directory name, or volume label syntax is incorrect` at `:app:compileDebugJavaWithJavac` | backslashes in `local.properties` — see §2 |
| `Unsupported class file major version` / AGP demands JDK 17 | `JAVA_HOME` not set, or pointing at a JDK older than 17 |
| `SDK location not found` | `local.properties` missing, or `sdk.dir` wrong |
| `Failed to install the following SDK components` | licences not accepted — rerun `sdkmanager --licenses` (§1) |
| `Minimum supported Gradle version is 8.7` | invoking an older Gradle than the 8.7 in §1 |
| App launches, screen black, HUD says `Model load failed: …` | no `.onnx` in `assets/`, or a name that matched nothing in `ModelSpec.PREFERRED_*` |
| Boxes visible but offset or scaled wrong | the `app:scaleType` on `PreviewView` in `activity_main.xml` no longer matches `previewFit` in `OverlayView.kt` |
| Overlay lags behind the preview | backpressure strategy changed away from `STRATEGY_KEEP_ONLY_LATEST` |
| Analysis stops after ~3 frames | an `ImageProxy` is not being closed in a `finally` |
