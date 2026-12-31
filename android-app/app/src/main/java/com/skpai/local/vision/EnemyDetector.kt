package com.skpai.local.vision

import com.skpai.local.config.NormRect
import com.skpai.local.config.SkpConfig
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import kotlin.math.hypot

/**
 * Real-time monster & boss detector for Soul Knight Prequel (VN).
 *
 * Key upgrades over naive global red-density check:
 * 1. Dual-hue crimson red detection (H in [0..12] U [165..179]) so red enemy HP bars & telegraphs never get missed.
 * 2. Dynamically masks out our own FloatingOverlayController rectangle (e.g. red STOP button!),
 *    top-left HP portrait, top-right minimap/bag, left joystick, and bottom-right skill/potion bar.
 * 3. Detects Top-Center Boss / Target HP bar independently.
 * 4. Tracks incoming player HP drops as an emergency combat trigger so undamaged mobs hitting the hero
 *    immediately trigger counter-attack even before their HP bars appear.
 */
class EnemyDetector {
    private var prevHpRatio: Float = 1f
    private var lastDamageTriggerMs: Long = 0L

    fun reset() {
        prevHpRatio = 1f
        lastDamageTriggerMs = 0L
    }

    fun detect(
        hsvFrame: Mat,
        hud: HudMetrics,
        config: SkpConfig,
        overlayRectNorm: NormRect?,
        nowMs: Long
    ): EnemyPerception {
        val w = hsvFrame.cols()
        val h = hsvFrame.rows()
        if (w <= 0 || h <= 0 || !hud.inDungeon || hud.isDarkLoading) {
            prevHpRatio = hud.hpRatio
            return EnemyPerception()
        }

        // Trigger C: Incoming damage reflex (if HP dropped >= 4% while in dungeon)
        if (prevHpRatio > 0.15f && hud.hpRatio > 0.02f && (prevHpRatio - hud.hpRatio) >= 0.04f) {
            lastDamageTriggerMs = nowMs
        }
        prevHpRatio = hud.hpRatio
        val damageTriggered = (nowMs - lastDamageTriggerMs) in 0L..1800L

        // Trigger B: Top-center Boss / Elite target HP bar
        val bossBarActive = hud.bossBarRatio >= BOSS_BAR_THRESHOLD

        // Trigger A: Localized enemy HP bars & crimson threats inside gameplay arena
        val area = config.rois.combatArea
        val roi = HudAndStateAnalyzer.submat(hsvFrame, area)
            ?: return EnemyPerception(
                detected = bossBarActive || damageTriggered,
                bossBarActive = bossBarActive,
                damageTriggered = damageTriggered
            )

        val maskLow = Mat()
        val maskHigh = Mat()
        val mask = Mat()
        val hierarchy = Mat()
        val contours = ArrayList<MatOfPoint>()
        try {
            val lowR = config.hsvRanges.enemyBarRed
            Core.inRange(
                roi,
                Scalar(lowR.hMin.toDouble(), lowR.sMin.toDouble(), lowR.vMin.toDouble()),
                Scalar(lowR.hMax.coerceAtLeast(11).toDouble(), lowR.sMax.toDouble(), lowR.vMax.toDouble()),
                maskLow
            )
            Core.inRange(
                roi,
                Scalar(166.0, lowR.sMin.coerceAtLeast(135).toDouble(), lowR.vMin.coerceAtLeast(120).toDouble()),
                Scalar(179.0, 255.0, 255.0),
                maskHigh
            )
            Core.bitwise_or(maskLow, maskHigh, mask)

            val rw = roi.cols()
            val rh = roi.rows()
            val areaW = (area.right - area.left).coerceAtLeast(0.01f)
            val areaH = (area.bottom - area.top).coerceAtLeast(0.01f)

            // Dynamically mask out our own floating overlay HUD (prevents red STOP button false positives!)
            if (overlayRectNorm != null) {
                maskOutNormRect(
                    mask,
                    NormRect(
                        (overlayRectNorm.left - 0.015f).coerceIn(0f, 1f),
                        (overlayRectNorm.top - 0.015f).coerceIn(0f, 1f),
                        (overlayRectNorm.right + 0.015f).coerceIn(0f, 1f),
                        (overlayRectNorm.bottom + 0.020f).coerceIn(0f, 1f)
                    ),
                    area, rw, rh, areaW, areaH
                )
            }
            // Mask out top-left HP portrait, top-right minimap/bag, bottom-right skills/potions, left joystick
            maskOutNormRect(mask, NormRect(0.00f, 0.00f, 0.11f, 0.24f), area, rw, rh, areaW, areaH)
            maskOutNormRect(mask, NormRect(0.77f, 0.00f, 1.00f, 0.28f), area, rw, rh, areaW, areaH)
            maskOutNormRect(mask, NormRect(0.57f, 0.72f, 1.00f, 1.00f), area, rw, rh, areaW, areaH)
            maskOutNormRect(mask, NormRect(0.00f, 0.58f, 0.27f, 1.00f), area, rw, rh, areaW, areaH)
            // Mask out top-center boss HP bar from arena localization (already tracked separately)
            maskOutNormRect(mask, NormRect(0.34f, 0.00f, 0.65f, 0.10f), area, rw, rh, areaW, areaH)

            val nonZero = Core.countNonZero(mask).toFloat()
            val cleanedDensity = (nonZero / (rw * rh).coerceAtLeast(1)).coerceIn(0f, 1f)

            Imgproc.findContours(mask, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)

            // Scale minimum contour area proportionally to capture width (480px vs 224px)
            val scaleFactor = (w / 480f).coerceIn(0.4f, 2.0f)
            val minArea = 5.0 * scaleFactor * scaleFactor
            val maxArea = 2200.0 * scaleFactor * scaleFactor

            var validCount = 0
            var bestScore = Float.POSITIVE_INFINITY
            var nearestX = 0.5f
            var nearestY = 0.5f
            var nearestDist = 1f

            for (contour in contours) {
                val cArea = Imgproc.contourArea(contour)
                if (cArea in minArea..maxArea) {
                    val m = Imgproc.moments(contour)
                    if (m.m00 > 0.0) {
                        val lx = (m.m10 / m.m00).toFloat() / rw.coerceAtLeast(1)
                        val ly = (m.m01 / m.m00).toFloat() / rh.coerceAtLeast(1)
                        val nx = area.left + lx * areaW
                        val ny = area.top + ly * areaH
                        val dist = hypot((nx - 0.5f).toDouble(), (ny - 0.5f).toDouble()).toFloat()
                        validCount++
                        // Prioritize nearby monsters; mildly favor larger HP-bar/boss blobs
                        val score = dist - (cArea.toFloat().coerceAtMost(120f) / 1500f)
                        if (score < bestScore) {
                            bestScore = score
                            nearestX = nx
                            nearestY = ny
                            nearestDist = dist
                        }
                    }
                }
                contour.release()
            }

            val hasLocalized = validCount > 0
            val detected = hasLocalized || bossBarActive || damageTriggered || cleanedDensity >= MIN_CLEAN_RED_DENSITY
            val dirX: Float
            val dirY: Float
            if (hasLocalized && nearestDist > 1e-3f) {
                dirX = (nearestX - 0.5f) / nearestDist
                dirY = (nearestY - 0.5f) / nearestDist
            } else {
                dirX = 0f
                dirY = 0f
            }

            return EnemyPerception(
                detected = detected,
                enemyCount = validCount,
                bossBarActive = bossBarActive,
                damageTriggered = damageTriggered,
                nearestNormX = nearestX,
                nearestNormY = nearestY,
                dirX = dirX,
                dirY = dirY,
                distNorm = nearestDist,
                enemyRedDensity = cleanedDensity,
                hasLocalizedTarget = hasLocalized
            )
        } finally {
            hierarchy.release()
            mask.release()
            maskHigh.release()
            maskLow.release()
            roi.release()
        }
    }

    private fun maskOutNormRect(
        mask: Mat,
        rect: NormRect,
        area: NormRect,
        rw: Int,
        rh: Int,
        areaW: Float,
        areaH: Float
    ) {
        val x1 = (((rect.left - area.left) / areaW) * rw).toInt().coerceIn(0, rw)
        val y1 = (((rect.top - area.top) / areaH) * rh).toInt().coerceIn(0, rh)
        val x2 = (((rect.right - area.left) / areaW) * rw).toInt().coerceIn(0, rw)
        val y2 = (((rect.bottom - area.top) / areaH) * rh).toInt().coerceIn(0, rh)
        if (x2 > x1 && y2 > y1) {
            Imgproc.rectangle(
                mask,
                Point(x1.toDouble(), y1.toDouble()),
                Point((x2 - 1).toDouble(), (y2 - 1).toDouble()),
                Scalar(0.0),
                -1
            )
        }
    }

    companion object {
        const val BOSS_BAR_THRESHOLD = 0.025f
        const val MIN_CLEAN_RED_DENSITY = 0.0012f
    }
}
