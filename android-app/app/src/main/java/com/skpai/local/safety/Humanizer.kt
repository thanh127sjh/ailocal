package com.skpai.local.safety

import com.skpai.local.config.SkpConfig
import java.util.Random
import kotlin.math.hypot

/**
 * Adds human-like motion smoothing, tap coordinate jitter, randomized hold times,
 * and organic periodic town breaks for long overnight farming sessions.
 */
class Humanizer(
    private var config: SkpConfig,
    private val rng: Random = Random()
) {
    private var smoothDx = 0f
    private var smoothDy = 0f
    private var nextMicroBreakRuns = 0
    private var lastMicroBreakRunCount = 0
    private var lastLongBreakMs = 0L

    init {
        scheduleNextMicroBreak(0)
    }

    fun updateConfig(newConfig: SkpConfig) {
        config = newConfig
    }

    fun smoothJoystick(targetDx: Float, targetDy: Float): Pair<Float, Float> {
        val targetMag = hypot(targetDx.toDouble(), targetDy.toDouble()).toFloat()
        if (targetMag < 0.05f) {
            smoothDx = 0f
            smoothDy = 0f
            return 0f to 0f
        }
        val a = config.humanizer.joystickEmaAlpha.coerceIn(0.1f, 1.0f)
        smoothDx = smoothDx * (1f - a) + targetDx * a
        smoothDy = smoothDy * (1f - a) + targetDy * a

        // Subtle organic micro-tremor (~1.5% radius)
        val jitterX = (rng.nextGaussian() * 0.015).toFloat()
        val jitterY = (rng.nextGaussian() * 0.015).toFloat()
        val fx = (smoothDx + jitterX).coerceIn(-1f, 1f)
        val fy = (smoothDy + jitterY).coerceIn(-1f, 1f)
        return fx to fy
    }

    fun randomTapJitterPx(): Pair<Float, Float> {
        val sigma = config.humanizer.tapJitterSigmaPx.toDouble()
        val cap = config.humanizer.tapJitterMaxPx
        val jx = (rng.nextGaussian() * sigma).toFloat().coerceIn(-cap, cap)
        val jy = (rng.nextGaussian() * sigma).toFloat().coerceIn(-cap, cap)
        return jx to jy
    }

    fun randomTapHoldMs(): Long {
        val minMs = config.humanizer.tapHoldMinMs
        val maxMs = config.humanizer.tapHoldMaxMs.coerceAtLeast(minMs)
        return minMs + rng.nextInt((maxMs - minMs + 1).toInt())
    }

    /**
     * Checks in Town whether a scheduled micro-break or long thermal/organic break is due.
     * Returns break duration in ms (0 if no break needed).
     */
    fun pollScheduledBreakMs(completedRuns: Int, nowMs: Long): Long {
        if (lastLongBreakMs == 0L) lastLongBreakMs = nowMs

        val longIntervalMs = config.humanizer.longBreakEveryMin * 60_000L
        if (nowMs - lastLongBreakMs >= longIntervalMs) {
            lastLongBreakMs = nowMs
            lastMicroBreakRunCount = completedRuns
            scheduleNextMicroBreak(completedRuns)
            val minS = config.humanizer.longBreakMinSec
            val maxS = config.humanizer.longBreakMaxSec.coerceAtLeast(minS)
            return (minS + rng.nextInt(maxS - minS + 1)) * 1000L
        }

        if (completedRuns >= nextMicroBreakRuns && completedRuns > lastMicroBreakRunCount) {
            lastMicroBreakRunCount = completedRuns
            scheduleNextMicroBreak(completedRuns)
            val minS = config.humanizer.microBreakMinSec
            val maxS = config.humanizer.microBreakMaxSec.coerceAtLeast(minS)
            return (minS + rng.nextInt(maxS - minS + 1)) * 1000L
        }

        return 0L
    }

    private fun scheduleNextMicroBreak(fromRuns: Int) {
        val minR = config.humanizer.microBreakMinRuns.coerceAtLeast(1)
        val maxR = config.humanizer.microBreakMaxRuns.coerceAtLeast(minR)
        nextMicroBreakRuns = fromRuns + minR + rng.nextInt(maxR - minR + 1)
    }
}
