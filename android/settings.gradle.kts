// Settings for the Heimdall ExamWatch Android proof-of-concept.
//
// Kept deliberately minimal: one app module, no version catalog, so that the
// only places a version number appears are this file's plugin block resolution
// (repositories) and app/build.gradle.kts. See android/BUILD.md for the exact
// AGP / Gradle / Kotlin trio and why those three specific versions.

pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    // PREFER_SETTINGS would break nothing here, but FAIL_ON_PROJECT_REPOS is the
    // AGP 8.x default and keeps repository declarations in exactly one place.
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "HeimdallExamWatch"
include(":app")
