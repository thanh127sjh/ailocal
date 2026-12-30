package com.skpai.local.vision

import com.skpai.local.config.HsvRange
import com.skpai.local.config.SkpConfig
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import kotlin.math.hypot

/**
 * Parses the top-right Soul Knight Prequel minimap ROI to steer exploration across rooms without looping.
 * Priority: Boss marker > Portal marker > Unexplored bright corridor frontier.
 */
class MinimapNavigator {
    private var lastPlayerPxX = -1f
    private var lastPlayerPxY = -1f
    private var lastSampleTs = 0L
    private var cachedDeltaPx = 0f

    fun analyze(hsvFrame: Mat, config: SkpConfig, nowMs: Long): MinimapGuidance {
        val roi = HudAndStateAnalyzer.submat(hsvFrame, config.rois.minimap)
            ?: return MinimapGuidance()
        try {
            val w = roi.cols().toFloat().coerceAtLeast(1f)
            val h = roi.rows().toFloat().coerceAtLeast(1f)

            val playerPt = findCentroid(roi, config.hsvRanges.minimapPlayer, minPixels = 4)
                ?: return MinimapGuidance(minimapVisible = false)

            // Update movement delta roughly every 500ms for stuck detection
            if (lastPlayerPxX >= 0f && nowMs - lastSampleTs >= 450L) {
                cachedDeltaPx = hypot(
                    (playerPt.first - lastPlayerPxX).toDouble(),
                    (playerPt.second - lastPlayerPxY).toDouble()
                ).toFloat()
                lastPlayerPxX = playerPt.first
                lastPlayerPxY = playerPt.second
                lastSampleTs = nowMs
            } else if (lastPlayerPxX < 0f) {
                lastPlayerPxX = playerPt.first
                lastPlayerPxY = playerPt.second
                lastSampleTs = nowMs
            }

            // Priority 1: Boss icon
            val bossPt = findCentroid(roi, config.hsvRanges.minimapBoss, minPixels = 6)
            if (bossPt != null) {
                return buildGuidance(playerPt, bossPt, w, h, NavTargetType.BOSS)
            }

            // Priority 2: Next-stage portal icon
            val portalPt = findCentroid(roi, config.hsvRanges.minimapPortal, minPixels = 6)
            if (portalPt != null) {
                return buildGuidance(playerPt, portalPt, w, h, NavTargetType.PORTAL)
            }

            // Priority 3: Frontier (furthest bright/gray walkable corridor edge away from player)
            val frontierPt = findWalkableFrontier(roi, playerPt)
            if (frontierPt != null) {
                return buildGuidance(playerPt, frontierPt, w, h, NavTargetType.FRONTIER)
            }

            return MinimapGuidance(
                playerPosX = playerPt.first / w,
                playerPosY = playerPt.second / h,
                movementDeltaPx = cachedDeltaPx,
                minimapVisible = true
            )
        } finally {
            roi.release()
        }
    }

    fun resetTracking() {
        lastPlayerPxX = -1f
        lastPlayerPxY = -1f
        cachedDeltaPx = 0f
    }

    private fun buildGuidance(
        player: Pair<Float, Float>,
        target: Pair<Float, Float>,
        w: Float,
        h: Float,
        type: NavTargetType
    ): MinimapGuidance {
        val dx = target.first - player.first
        val dy = target.second - player.second
        val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat().coerceAtLeast(1e-3f)
        return MinimapGuidance(
            dirX = dx / dist,
            dirY = dy / dist,
            targetType = type,
            playerPosX = player.first / w,
            playerPosY = player.second / h,
            movementDeltaPx = cachedDeltaPx,
            minimapVisible = true
        )
    }

    private fun findCentroid(roiHsv: Mat, range: HsvRange, minPixels: Int): Pair<Float, Float>? {
        val mask = Mat()
        return try {
            Core.inRange(roiHsv, HudAndStateAnalyzer.lower(range), HudAndStateAnalyzer.upper(range), mask)
            val count = Core.countNonZero(mask)
            if (count < minPixels) return null
            val moments = Imgproc.moments(mask, true)
            if (moments.m00 <= 0.0) return null
            (moments.m10 / moments.m00).toFloat() to (moments.m01 / moments.m00).toFloat()
        } finally {
            mask.release()
        }
    }

    private fun findWalkableFrontier(roiHsv: Mat, player: Pair<Float, Float>): Pair<Float, Float>? {
        val walkable = Mat()
        return try {
            // Walkable dungeon rooms on SKP minimap are typically low-saturation mid-bright pixels
            Core.inRange(roiHsv, Scalar(0.0, 0.0, 70.0), Scalar(179.0, 75.0, 210.0), walkable)
            if (Core.countNonZero(walkable) < 20) return null
            val moments = Imgproc.moments(walkable, true)
            if (moments.m00 <= 0.0) return null
            val cx = (moments.m10 / moments.m00).toFloat()
            val cy = (moments.m01 / moments.m00).toFloat()
            val dist = hypot((cx - player.first).toDouble(), (cy - player.second).toDouble()).toFloat()
            if (dist < 2.0f) {
                // Default slight exploration sweep toward top-right (common SKP progression direction)
                (player.first + 8f) to (player.second - 4f)
            } else {
                cx to cy
            }
        } finally {
            walkable.release()
        }
    }
}
