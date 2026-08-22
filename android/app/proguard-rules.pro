# ONNX Runtime reaches these from JNI, so a shrinker cannot see the references.
# Release builds in this PoC do not minify, but keep the rules here so that turning
# minification on later does not silently break model loading.
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**
