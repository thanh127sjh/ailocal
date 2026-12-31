package com.skpai.local.brain

import android.graphics.Bitmap
import com.skpai.local.io.TouchCoordinateMapper
import com.skpai.local.vision.HudMetrics

data class CombatAction(
    val joyDx: Float,
    val joyDy: Float,
    val joyClass: Int,
    val joyConfidence: Float,
    val buttonFlags: BooleanArray, // [attack, skill1, skill2, skill3, skill4, dash, swapPage]
    val buttonProbs: FloatArray = FloatArray(TouchCoordinateMapper.NUM_POLICY_BUTTONS)
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is CombatAction) return false
        return joyDx == other.joyDx &&
            joyDy == other.joyDy &&
            joyClass == other.joyClass &&
            joyConfidence == other.joyConfidence &&
            buttonFlags.contentEquals(other.buttonFlags) &&
            buttonProbs.contentEquals(other.buttonProbs)
    }

    override fun hashCode(): Int {
        var r = joyDx.hashCode()
        r = 31 * r + joyDy.hashCode()
        r = 31 * r + joyClass
        r = 31 * r + joyConfidence.hashCode()
        r = 31 * r + buttonFlags.contentHashCode()
        r = 31 * r + buttonProbs.contentHashCode()
        return r
    }

    companion object {
        val IDLE = CombatAction(
            0f,
            0f,
            0,
            1f,
            BooleanArray(TouchCoordinateMapper.NUM_POLICY_BUTTONS),
            FloatArray(TouchCoordinateMapper.NUM_POLICY_BUTTONS)
        )

        fun fromModelOutput(
            joyProbs: FloatArray,
            btnProbs: FloatArray,
            buttonThreshold: Float = 0.35f
        ): CombatAction {
            var bestCls = 0
            var bestProb = Float.NEGATIVE_INFINITY
            val limit = joyProbs.size.coerceAtMost(TouchCoordinateMapper.NUM_JOY_CLASSES)
            for (i in 0 until limit) {
                if (joyProbs[i] > bestProb) {
                    bestProb = joyProbs[i]
                    bestCls = i
                }
            }
            val (dx, dy) = TouchCoordinateMapper.joyClassToVector(bestCls)
            val probs = FloatArray(TouchCoordinateMapper.NUM_POLICY_BUTTONS) { idx ->
                if (idx < btnProbs.size) btnProbs[idx].coerceIn(0f, 1f) else 0f
            }
            val flags = BooleanArray(TouchCoordinateMapper.NUM_POLICY_BUTTONS) { idx ->
                probs[idx] >= buttonThreshold
            }
            return CombatAction(dx, dy, bestCls, bestProb.coerceIn(0f, 1f), flags, probs)
        }

        fun buildAuxState9(hud: HudMetrics, prevJoyDx: Float, prevJoyDy: Float): FloatArray {
            val sr = hud.skillReady
            return floatArrayOf(
                hud.hpRatio.coerceIn(0f, 1f),
                hud.mpRatio.coerceIn(0f, 1f),
                if (sr.isNotEmpty()) sr[0] else 1f,
                if (sr.size > 1) sr[1] else 1f,
                if (sr.size > 2) sr[2] else 1f,
                if (sr.size > 3) sr[3] else 1f,
                if (sr.size > 4) sr[4] else 1f,
                prevJoyDx.coerceIn(-1f, 1f),
                prevJoyDy.coerceIn(-1f, 1f)
            )
        }
    }
}

/**
 * Zero-GC temporal ring buffer stacking 4 consecutive RGB frames (224x128x3 -> NHWC 128x224x12).
 */
class FrameStackBuffer(
    val width: Int = 224,
    val height: Int = 128,
    val stackSize: Int = 4
) {
    private val pixelsPerFrame = width * height
    private val channelsPerFrame = 3
    private val totalChannels = stackSize * channelsPerFrame
    private val frameSlots = Array(stackSize) { FloatArray(pixelsPerFrame * channelsPerFrame) }
    private val intPixelBuf = IntArray(pixelsPerFrame)
    private val stackedOutput = FloatArray(pixelsPerFrame * totalChannels)
    private var head = 0
    private var filled = 0

    fun pushBitmap(srcBitmap: Bitmap) {
        val scaled = if (srcBitmap.width == width && srcBitmap.height == height) {
            srcBitmap
        } else {
            Bitmap.createScaledBitmap(srcBitmap, width, height, true)
        }
        try {
            scaled.getPixels(intPixelBuf, 0, width, 0, 0, width, height)
            val dst = frameSlots[head]
            var outIdx = 0
            for (i in 0 until pixelsPerFrame) {
                val px = intPixelBuf[i]
                dst[outIdx++] = ((px ushr 16) and 0xFF) / 255.0f
                dst[outIdx++] = ((px ushr 8) and 0xFF) / 255.0f
                dst[outIdx++] = (px and 0xFF) / 255.0f
            }
            // On first frame, duplicate across all slots so cold start has valid history
            if (filled == 0) {
                for (s in 1 until stackSize) {
                    System.arraycopy(dst, 0, frameSlots[s], 0, dst.size)
                }
                filled = stackSize
            }
            head = (head + 1) % stackSize
        } finally {
            if (scaled !== srcBitmap) {
                scaled.recycle()
            }
        }
    }

    /** Packs oldest->newest frames along channel axis [H, W, stackSize * 3]. */
    fun buildStackedTensor(): FloatArray {
        for (s in 0 until stackSize) {
            val slotIdx = (head + s) % stackSize
            val slot = frameSlots[slotIdx]
            val chOffset = s * channelsPerFrame
            var srcIdx = 0
            var dstBase = chOffset
            for (p in 0 until pixelsPerFrame) {
                stackedOutput[dstBase] = slot[srcIdx++]
                stackedOutput[dstBase + 1] = slot[srcIdx++]
                stackedOutput[dstBase + 2] = slot[srcIdx++]
                dstBase += totalChannels
            }
        }
        return stackedOutput
    }

    fun reset() {
        head = 0
        filled = 0
    }
}
