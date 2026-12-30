package com.skpai.local.io

import android.graphics.Bitmap
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.os.Handler
import android.os.HandlerThread
import java.util.concurrent.atomic.AtomicReference

data class CapturedFrame(
    val bitmap: Bitmap,
    val timestampMs: Long,
    val dHash: Long
)

/**
 * Low-memory downsampled MediaProjection screen capture (default 480x216 = 25x fewer pixels than 1080p).
 * Reuses a fixed pair of double-buffered Bitmaps to keep GC pause near zero overnight.
 */
class MediaProjectionCapture(
    private val width: Int,
    private val height: Int,
    private val densityDpi: Int
) {
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var handlerThread: HandlerThread? = null

    private val latestFrame = AtomicReference<CapturedFrame?>(null)
    private var frontBitmap: Bitmap? = null
    private var backBitmap: Bitmap? = null
    private var paddedBitmap: Bitmap? = null
    private var useFront = true

    fun start(mediaProjection: MediaProjection) {
        stop()
        handlerThread = HandlerThread("skp-capture-thread").apply { start() }
        val handler = Handler(handlerThread!!.looper)

        frontBitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        backBitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)

        imageReader = ImageReader.newInstance(width, height, PixelFormat.RGBA_8888, 2).apply {
            setOnImageAvailableListener({ reader ->
                val img = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
                try {
                    processImage(img)
                } finally {
                    img.close()
                }
            }, handler)
        }

        virtualDisplay = mediaProjection.createVirtualDisplay(
            "SkpAiCapture",
            width,
            height,
            densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            imageReader!!.surface,
            null,
            handler
        )
    }

    fun getLatestFrame(): CapturedFrame? = latestFrame.get()

    private fun processImage(image: Image) {
        val plane = image.planes[0]
        val buffer = plane.buffer
        val pixelStride = plane.pixelStride
        val rowStride = plane.rowStride
        val rowPadding = rowStride - pixelStride * image.width

        val target = (if (useFront) frontBitmap else backBitmap) ?: return
        useFront = !useFront

        if (rowPadding == 0) {
            buffer.rewind()
            target.copyPixelsFromBuffer(buffer)
        } else {
            val paddedWidth = image.width + rowPadding / pixelStride
            val padBmp = paddedBitmap?.takeIf { it.width == paddedWidth && it.height == image.height }
                ?: Bitmap.createBitmap(paddedWidth, image.height, Bitmap.Config.ARGB_8888).also {
                    paddedBitmap?.recycle()
                    paddedBitmap = it
                }
            buffer.rewind()
            padBmp.copyPixelsFromBuffer(buffer)
            val pixels = IntArray(width * height)
            padBmp.getPixels(pixels, 0, width, 0, 0, width, height)
            target.setPixels(pixels, 0, width, 0, 0, width, height)
        }

        val hash = computeDHash(target)
        latestFrame.set(CapturedFrame(target, System.currentTimeMillis(), hash))
    }

    /** 64-bit difference hash (9x8 grayscale grid) for fast frozen-screen Watchdog detection. */
    private fun computeDHash(bmp: Bitmap): Long {
        var hash = 0L
        val stepX = (bmp.width / 9).coerceAtLeast(1)
        val stepY = (bmp.height / 8).coerceAtLeast(1)
        var bit = 0
        for (row in 0 until 8) {
            val y = (row * stepY + stepY / 2).coerceAtMost(bmp.height - 1)
            var prevLuma = luma(bmp.getPixel((stepX / 2).coerceAtMost(bmp.width - 1), y))
            for (col in 1 until 9) {
                val x = (col * stepX + stepX / 2).coerceAtMost(bmp.width - 1)
                val curLuma = luma(bmp.getPixel(x, y))
                if (curLuma > prevLuma) {
                    hash = hash or (1L shl bit)
                }
                prevLuma = curLuma
                bit++
            }
        }
        return hash
    }

    private fun luma(argb: Int): Int {
        val r = (argb ushr 16) and 0xFF
        val g = (argb ushr 8) and 0xFF
        val b = argb and 0xFF
        return (r * 77 + g * 150 + b * 29) ushr 8
    }

    fun stop() {
        runCatching { virtualDisplay?.release() }
        virtualDisplay = null
        runCatching { imageReader?.close() }
        imageReader = null
        handlerThread?.quitSafely()
        handlerThread = null
        latestFrame.set(null)
        frontBitmap?.recycle()
        backBitmap?.recycle()
        paddedBitmap?.recycle()
        frontBitmap = null
        backBitmap = null
        paddedBitmap = null
    }
}
