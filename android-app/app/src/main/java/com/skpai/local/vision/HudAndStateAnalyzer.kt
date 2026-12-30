package com.skpai.local.vision

import android.graphics.Bitmap
import com.skpai.local.config.ControlCircle
import com.skpai.local.config.HsvRange
import com.skpai.local.config.NormRect
import com.skpai.local.config.SkpConfig
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc

/**
 * Lightweight OpenCV HUD & combat-presence analyzer.
 * Reuses reusable Mats to avoid native heap fragmentation over overnight sessions.
 */
class HudAndStateAnalyzer {
    // Lazy-initialized AFTER OpenCVLoader.initLocal() loads libopencv_java4.so
    private var rgbaMat: Mat? = null
    private var bgrMat: Mat? = null
    private var hsvMat: Mat? = null

    fun convertBitmapToHsv(bitmap: Bitmap): Mat {
        val rgba = rgbaMat ?: Mat().also { rgbaMat = it }
        val bgr = bgrMat ?: Mat().also { bgrMat = it }
        val hsv = hsvMat ?: Mat().also { hsvMat = it }
        Utils.bitmapToMat(bitmap, rgba)
        Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)
        Imgproc.cvtColor(bgr, hsv, Imgproc.COLOR_BGR2HSV)
        return hsv
    }

    fun analyzeHud(hsvFrame: Mat, config: SkpConfig): HudMetrics {
        val w = hsvFrame.cols()
        val h = hsvFrame.rows()
        if (w <= 0 || h <= 0) return HudMetrics()

        // Overall brightness for loading screen detection
        val meanScalar = Core.mean(hsvFrame)
        val meanValue = meanScalar.`val`[2].toFloat()
        val isDarkLoading = meanValue < 18.0f

        // Portrait semicircular HP/MP arcs occupy ~28% of their bounding boxes when 100% full
        val rawHpRatio = computeDualRangeRatio(
            hsvFrame,
            config.rois.hpBar,
            config.hsvRanges.hpRedLow,
            config.hsvRanges.hpRedHigh
        )
        val hpRatio = (rawHpRatio / 0.28f).coerceIn(0f, 1f)

        val rawMpRatio = computeRangeRatio(hsvFrame, config.rois.mpBar, config.hsvRanges.mpBlue)
        val mpRatio = (rawMpRatio / 0.28f).coerceIn(0f, 1f)

        // Enemy HP bar red pixel density in combat region
        val enemyDensity = computeRangeRatio(hsvFrame, config.rois.combatArea, config.hsvRanges.enemyBarRed)

        // Skill readiness: active skills have higher brightness/saturation than darkened cooldown icons
        val skillCircles = listOf(
            config.controls.skill1,
            config.controls.skill2,
            config.controls.skill3,
            config.controls.skill4,
            config.controls.dash
        )
        val skillReady = FloatArray(skillCircles.size) { idx ->
            estimateButtonReady(hsvFrame, skillCircles[idx])
        }

        // Death dialog heuristic: HP near 0 AND dark vignette / high contrast center dialog
        val deathMean = meanValueInRect(hsvFrame, config.rois.deathDialog)
        val isDeathLikely = !isDarkLoading && hpRatio < 0.03f && deathMean > 40f

        // Bag full red/orange exclamation badge near inventory icon
        val bagBadgeRatio = computeRangeRatio(hsvFrame, config.rois.bagFullBadge, config.hsvRanges.enemyBarRed)
        val isBagFullLikely = bagBadgeRatio > 0.06f

        return HudMetrics(
            hpRatio = hpRatio,
            mpRatio = mpRatio,
            skillReady = skillReady,
            enemyRedDensity = enemyDensity,
            isDarkLoading = isDarkLoading,
            isDeathScreenLikely = isDeathLikely,
            isBagFullLikely = isBagFullLikely
        )
    }

    private fun estimateButtonReady(hsvFrame: Mat, circle: ControlCircle): Float {
        val half = circle.radius * 0.45f
        val rect = NormRect(
            (circle.x - half).coerceIn(0f, 0.99f),
            (circle.y - half).coerceIn(0f, 0.99f),
            (circle.x + half).coerceIn(0.01f, 1f),
            (circle.y + half).coerceIn(0.01f, 1f)
        )
        val roi = submat(hsvFrame, rect) ?: return 1f
        return try {
            val mean = Core.mean(roi)
            val sat = mean.`val`[1]
            val v = mean.`val`[2]
            if (sat > 55.0 && v > 95.0) 1f else 0f
        } finally {
            roi.release()
        }
    }

    private fun computeDualRangeRatio(hsvFrame: Mat, rect: NormRect, r1: HsvRange, r2: HsvRange): Float {
        val roi = submat(hsvFrame, rect) ?: return 0f
        val m1 = Mat()
        val m2 = Mat()
        val combined = Mat()
        return try {
            Core.inRange(roi, lower(r1), upper(r1), m1)
            Core.inRange(roi, lower(r2), upper(r2), m2)
            Core.bitwise_or(m1, m2, combined)
            val nonZero = Core.countNonZero(combined).toFloat()
            val total = (roi.rows() * roi.cols()).coerceAtLeast(1).toFloat()
            (nonZero / total).coerceIn(0f, 1f)
        } finally {
            combined.release()
            m2.release()
            m1.release()
            roi.release()
        }
    }

    private fun computeRangeRatio(hsvFrame: Mat, rect: NormRect, range: HsvRange): Float {
        val roi = submat(hsvFrame, rect) ?: return 0f
        val mask = Mat()
        return try {
            Core.inRange(roi, lower(range), upper(range), mask)
            val nonZero = Core.countNonZero(mask).toFloat()
            val total = (roi.rows() * roi.cols()).coerceAtLeast(1).toFloat()
            (nonZero / total).coerceIn(0f, 1f)
        } finally {
            mask.release()
            roi.release()
        }
    }

    private fun meanValueInRect(hsvFrame: Mat, rect: NormRect): Float {
        val roi = submat(hsvFrame, rect) ?: return 0f
        return try {
            Core.mean(roi).`val`[2].toFloat()
        } finally {
            roi.release()
        }
    }

    fun release() {
        rgbaMat?.release()
        bgrMat?.release()
        hsvMat?.release()
        rgbaMat = null
        bgrMat = null
        hsvMat = null
    }

    companion object {
        fun lower(r: HsvRange): Scalar = Scalar(r.hMin.toDouble(), r.sMin.toDouble(), r.vMin.toDouble())
        fun upper(r: HsvRange): Scalar = Scalar(r.hMax.toDouble(), r.sMax.toDouble(), r.vMax.toDouble())

        fun submat(mat: Mat, rect: NormRect): Mat? {
            val w = mat.cols()
            val h = mat.rows()
            val x1 = (rect.left * w).toInt().coerceIn(0, (w - 1).coerceAtLeast(0))
            val y1 = (rect.top * h).toInt().coerceIn(0, (h - 1).coerceAtLeast(0))
            val x2 = (rect.right * w).toInt().coerceIn(x1 + 1, w)
            val y2 = (rect.bottom * h).toInt().coerceIn(y1 + 1, h)
            val rw = x2 - x1
            val rh = y2 - y1
            if (rw <= 0 || rh <= 0) return null
            return mat.submat(Rect(x1, y1, rw, rh))
        }
    }
}
