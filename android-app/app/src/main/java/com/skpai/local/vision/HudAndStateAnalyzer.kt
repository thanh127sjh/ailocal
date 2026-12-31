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
 * Lightweight OpenCV HUD & screen-state analyzer calibrated for Soul Knight Prequel (VN v1.14.0).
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

        // Overall brightness for dark loading screen detection
        val meanScalar = Core.mean(hsvFrame)
        val meanValue = meanScalar.`val`[2].toFloat()
        val isDarkLoading = meanValue < 22.0f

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

        // Town vs Dungeon separation verified on real SKP VN v1.14.0 frames:
        // - In Chillstead Town: golden square quest/event icon sits right next to minimap (goldRatio >= 0.08)
        //   AND semicircular blue MP arc is absent (rawMpRatio ~ 0.00).
        // - In Dungeon: gold icon is replaced by silver/gray dungeon icon (goldRatio == 0.00)
        //   AND circular HP/MP portrait ring is present (rawMpRatio >= 0.06 or rawHpRatio >= 0.12).
        val townGoldRatio = computeRangeRatio(
            hsvFrame,
            TOWN_GOLD_ICON_ROI,
            TOWN_GOLD_HSV
        )
        val inTown = !isDarkLoading && townGoldRatio >= 0.08f
        val inDungeon = !isDarkLoading && !inTown && (rawMpRatio >= 0.06f || rawHpRatio >= 0.12f)
        val inCutsceneOrMenu = !isDarkLoading && !inTown && !inDungeon

        // Top-center Boss / Targeted Enemy HP bar (dual-hue red)
        val bossBarRatio = computeDualRangeRatio(
            hsvFrame,
            BOSS_BAR_ROI,
            BOSS_RED_LOW,
            BOSS_RED_HIGH
        )

        // Dual-hue enemy red density fallback (refined with overlay masking in EnemyDetector)
        val enemyDensity = computeDualRangeRatio(
            hsvFrame,
            config.rois.combatArea,
            config.hsvRanges.enemyBarRed,
            BOSS_RED_HIGH
        )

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

        // Death dialog heuristic: NEVER triggers in Town! Requires both HP & MP gone plus dialog center bright.
        val deathMean = meanValueInRect(hsvFrame, config.rois.deathDialog)
        val isDeathLikely = !isDarkLoading && !inTown && !inDungeon &&
            hpRatio < 0.03f && rawMpRatio < 0.03f && deathMean > 45f

        // Bag full red/orange exclamation badge near inventory icon
        val bagBadgeRatio = computeRangeRatio(hsvFrame, config.rois.bagFullBadge, config.hsvRanges.enemyBarRed)
        val isBagFullLikely = bagBadgeRatio > 0.06f

        return HudMetrics(
            hpRatio = hpRatio,
            mpRatio = mpRatio,
            skillReady = skillReady,
            enemyRedDensity = enemyDensity,
            bossBarRatio = bossBarRatio,
            inTown = inTown,
            inDungeon = inDungeon,
            inCutsceneOrMenu = inCutsceneOrMenu,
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
            if (sat > 45.0 && v > 90.0) 1f else 0f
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
        private val TOWN_GOLD_ICON_ROI = NormRect(0.905f, 0.020f, 0.955f, 0.115f)
        private val TOWN_GOLD_HSV = HsvRange(15, 110, 140, 35, 255, 255)
        private val BOSS_BAR_ROI = NormRect(0.350f, 0.015f, 0.620f, 0.085f)
        private val BOSS_RED_LOW = HsvRange(0, 135, 120, 12, 255, 255)
        private val BOSS_RED_HIGH = HsvRange(165, 135, 120, 179, 255, 255)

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
