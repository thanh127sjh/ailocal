# Keep Shizuku UserService and AIDL classes for reflective instantiation
-keep class com.skpai.local.io.SkpUserService { *; }
-keep interface com.skpai.local.io.ISkpShizukuService { *; }
-keep class com.skpai.local.io.ISkpShizukuService$* { *; }
-keep interface com.skpai.local.io.ITouchEventCallback { *; }
-keep class com.skpai.local.io.ITouchEventCallback$* { *; }

# Keep kotlinx.serialization models
-keepattributes *Annotation*, InnerClasses
-keep class com.skpai.local.config.** { *; }

# Keep LiteRT and OpenCV native entry points
-keep class com.google.ai.edge.litert.** { *; }
-keep class org.opencv.** { *; }
