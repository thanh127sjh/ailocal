package com.skpai.local.vision

import com.skpai.local.config.HsvRange
import com.skpai.local.config.SkpConfig
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.imgproc.Imgproc
import kotlin.math.hypot

/**
 * Selective rare-loot detector for Soul Knight Prequel:
 * Targets ONLY Insane (Red), Monster/Boss Cards (Gold), Legendary (Orange), and Chests (Cyan),
 * ignoring common White/Green/Blue ground trash to maximize farming speed.
 * Requires multi-frame persistence (default 3 frames) to filter transient spell particles.
 */
class LootBeamDetector {
    private var lastCandidatePriority: LootPriority? = null
    private var lastCandidateX = -1f
    private var lastCandidateY = -1f
    private var persistenceCount = 0

    fun detect(hsvFrame: Mat, config: SkpConfig): LootTarget? {
        val roi = HudAndStateAnalyzer.submat(hsvFrame, config.rois.lootArea) ?: return null
        try {
            val candidates = listOf(
                LootPriority.INSANE_RED to config.hsvRanges.lootInsaneRed,
                LootPriority.CARD_GOLD to config.hsvRanges.lootCardGold,
                LootPriority.LEGENDARY_ORANGE to config.hsvRanges.lootLegendaryOrange,
                LootPriority.CHEST_CYAN to config.hsvRanges.lootChestCyan
            )

            var best: Pair<LootPriority, Pair<Float, Float>>? = null
            for ((priority, range) in candidates) {
                val pt = findStrongestBlob(roi, range, minArea = 18.0)
                if (pt != null) {
                    best = priority to pt
                    break
                }
            }

            if (best == null) {
                reset()
                return null
            }

            val rect = config.rois.lootArea
            val normX = rect.left + best.second.first * (rect.right - rect.left)
            val normY = rect.top + best.second.second * (rect.bottom - rect.top)

            val sameTarget = lastCandidatePriority == best.first &&
                hypot((normX - lastCandidateX).toDouble(), (normY - lastCandidateY).toDouble()) < 0.08
            if (sameTarget) {
                persistenceCount++
            } else {
                lastCandidatePriority = best.first
                persistenceCount = 1
            }
            lastCandidateX = normX
            lastCandidateY = normY

            if (persistenceCount < config.farmTarget.lootConfirmFrames) {
                return null
            }

            // Character stands at screen center (0.5, 0.5)
            val dx = normX - 0.5f
            val dy = normY - 0.5f
            val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
            val dirX = if (dist > 1e-3f) dx / dist else 0f
            val dirY = if (dist > 1e-3f) dy / dist else 0f

            return LootTarget(
                priority = best.first,
                normX = normX,
                normY = normY,
                dirX = dirX,
                dirY = dirY,
                distanceNorm = dist,
                inInteractRange = dist <= 0.11f,
                confirmedFrames = persistenceCount
            )
        } finally {
            roi.release()
        }
    }

    fun reset() {
        lastCandidatePriority = null
        persistenceCount = 0
        lastCandidateX = -1f
        lastCandidateY = -1f
    }

    private fun findStrongestBlob(roiHsv: Mat, range: HsvRange, minArea: Double): Pair<Float, Float>? {
        val mask = Mat()
        val hierarchy = Mat()
        val contours = ArrayList<MatOfPoint>()
        return try {
            Core.inRange(roiHsv, HudAndStateAnalyzer.lower(range), HudAndStateAnalyzer.upper(range), mask)
            Imgproc.findContours(mask, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
            var bestArea = minArea
            var bestPt: Pair<Float, Float>? = null
            val w = roiHsv.cols().toFloat().coerceAtLeast(1f)
            val h = roiHsv.rows().toFloat().coerceAtLeast(1f)

            for (contour in contours) {
                val area = Imgproc.contourArea(contour)
                if (area > bestArea) {
                    val m = Imgproc.moments(contour)
                    if (m.m00 > 0.0) {
                        bestArea = area
                        bestPt = (m.m10 / m.m00).toFloat() / w to (m.m01 / m.m00).toFloat() / h
                    }
                }
                contour.release()
            }
            bestPt
        } finally {
            hierarchy.release()
            mask.release()
        }
    }
}
