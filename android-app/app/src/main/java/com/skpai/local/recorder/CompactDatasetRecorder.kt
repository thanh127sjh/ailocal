package com.skpai.local.recorder

import android.graphics.Bitmap
import com.skpai.local.config.SkpConfig
import com.skpai.local.io.EncodedTouchAction
import com.skpai.local.vision.GameState
import java.io.BufferedOutputStream
import java.io.BufferedWriter
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.FileWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * Records synchronized 10 FPS downsampled frames (224x128 JPEG ~3.5KB/frame -> ~125MB/hour)
 * alongside real multi-touch actions from /dev/input/event4 (fts_ts) and DAgger correction tags.
 */
class CompactDatasetRecorder(
    private val config: SkpConfig
) {
    private var sessionDir: File? = null
    private var framesDir: File? = null
    private var actionsWriter: BufferedWriter? = null
    private var frameIndex = 0
    private var lastWriteMs = 0L

    @Volatile
    var isRecording: Boolean = false
        private set

    @Volatile
    var recordedFramesCount: Int = 0
        private set

    @Synchronized
    fun startSession(prefix: String = "session"): File? {
        stopAndZip()
        return runCatching {
            val dsRoot = config.datasetsDir().apply { mkdirs() }
            val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            val dir = File(dsRoot, "${prefix}_$stamp").apply { mkdirs() }
            val fDir = File(dir, "frames").apply { mkdirs() }
            val writer = BufferedWriter(FileWriter(File(dir, "actions.jsonl"), true))

            sessionDir = dir
            framesDir = fDir
            actionsWriter = writer
            frameIndex = 0
            recordedFramesCount = 0
            lastWriteMs = 0L
            isRecording = true
            dir
        }.getOrNull()
    }

    @Synchronized
    fun recordFrameIfDue(
        bitmap: Bitmap,
        action: EncodedTouchAction,
        auxState9: FloatArray,
        state: GameState,
        isDaggerCorrection: Boolean,
        nowMs: Long
    ) {
        if (!isRecording) return
        // Target 10 FPS recording cadence (100ms interval) to keep dataset upload compact
        if (nowMs - lastWriteMs < 95L) return
        lastWriteMs = nowMs

        val fDir = framesDir ?: return
        val writer = actionsWriter ?: return
        val idx = ++frameIndex

        val scaled = if (bitmap.width == config.modelInputWidth && bitmap.height == config.modelInputHeight) {
            bitmap
        } else {
            Bitmap.createScaledBitmap(bitmap, config.modelInputWidth, config.modelInputHeight, true)
        }
        try {
            val frameFile = File(fDir, String.format(Locale.US, "%06d.jpg", idx))
            FileOutputStream(frameFile).use { fos ->
                scaled.compress(Bitmap.CompressFormat.JPEG, 80, fos)
            }

            val weight = if (isDaggerCorrection) 3.0f else 1.0f
            val btnsJson = action.buttons.joinToString(prefix = "[", postfix = "]")
            val auxJson = auxState9.joinToString(prefix = "[", postfix = "]") {
                String.format(Locale.US, "%.4f", it)
            }
            val line = String.format(
                Locale.US,
                "{\"idx\":%d,\"ts\":%d,\"joy_dx\":%.4f,\"joy_dy\":%.4f,\"joy_cls\":%d,\"btns\":%s,\"aux\":%s,\"state\":\"%s\",\"dagger\":%s,\"weight\":%.1f}",
                idx,
                nowMs,
                action.joyDx,
                action.joyDy,
                action.joyClass,
                btnsJson,
                auxJson,
                state.name,
                isDaggerCorrection.toString(),
                weight
            )
            writer.write(line)
            writer.newLine()
            if (idx % 20 == 0) writer.flush()
            recordedFramesCount = idx
        } catch (_: Throwable) {
            // Keep recording resilient on transient I/O errors
        } finally {
            if (scaled !== bitmap) {
                scaled.recycle()
            }
        }
    }

    @Synchronized
    fun stopAndZip(): File? {
        if (!isRecording) return null
        isRecording = false
        runCatching {
            actionsWriter?.flush()
            actionsWriter?.close()
        }
        actionsWriter = null

        val dir = sessionDir ?: return null
        sessionDir = null
        framesDir = null
        if (recordedFramesCount == 0) return null

        val zipFile = File(dir.parentFile, "${dir.name}.zip")
        return runCatching {
            ZipOutputStream(BufferedOutputStream(FileOutputStream(zipFile))).use { zos ->
                val buf = ByteArray(16 * 1024)
                dir.walkTopDown().filter { it.isFile }.forEach { file ->
                    val rel = file.relativeTo(dir).path.replace('\\', '/')
                    zos.putNextEntry(ZipEntry(rel))
                    FileInputStream(file).use { fis ->
                        var read: Int
                        while (fis.read(buf).also { read = it } > 0) {
                            zos.write(buf, 0, read)
                        }
                    }
                    zos.closeEntry()
                }
            }
            zipFile
        }.getOrNull()
    }
}
