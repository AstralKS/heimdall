// Root build file. Plugins are declared with `apply false` so the versions live
// in exactly one place and the app module just refers to them by id.
//
// VERSION TRIO (all three must agree or the build fails before compiling a line
// of Kotlin -- see android/BUILD.md):
//   Gradle             8.7      (gradle/wrapper/gradle-wrapper.properties)
//   Android Gradle Plugin 8.5.2 (requires Gradle >= 8.7, requires JDK 17)
//   Kotlin             1.9.24   (kotlin-android 1.9.24 supports AGP 8.5.x)
//
// Deliberately NOT using Kotlin 2.x + Compose: this app uses ViewBinding and a
// hand-drawn Canvas overlay, so there is no Compose-compiler-to-Kotlin version
// coupling to get wrong. That removes the single most common cause of a broken
// first build.
plugins {
    id("com.android.application") version "8.5.2" apply false
    id("org.jetbrains.kotlin.android") version "1.9.24" apply false
}
