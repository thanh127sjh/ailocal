package com.skpai.local.vision

import com.skpai.local.config.SkpConfig
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import java.util.Arrays
import kotlin.math.abs
import kotlin.math.hypot

/**
 * Self-calibrating biome-agnostic Minimap SLAM + Corridor Navigator for Soul Knight Prequel (VN).
 *
 * Designed specifically for SKP's player-centered scrolling procedural minimap:
 * 1. Learns the live floor brightness & hue directly around the minimap center (player always stands on floor),
 *    working across gray snow, purple void/valkyrie, forest, cave, and lava biomes without hardcoded floor hues.
 * 2. Tracks real player displacement via keyframe-anchored OpenCV matchTemplate odometry (masking out the static
 *    center player arrow and top-right badge so HUD pixels never bias correlation to zero).
 * 3. Automatically detects newly rendered procedural maps/floors (floor transition or sudden correlation drop)
 *    and resets OnlineMapLearner to learn the new map from scratch.
 * 4. Runs real-time BFS shortest-path navigation around walls & learned obstacles toward Boss > Portal >
 *    Unvisited Frontier > Least-Visited Backtrack.
 */
class MinimapNavigator {
    val mapLearner = OnlineMapLearner(gridSize = 96)

    private var keyframeGray: Mat? = null
    private var curGray: Mat? = null
    private var matchResult: Mat? = null
    private var hsvBuf = ByteArray(0)
    private var floodQueue = IntArray(0)

    private var lowCorrStreak = 0
    private var accumMovePx = 0f
    private var lastWindowTs = 0L
    private var reportedWindowDeltaPx = 0f
    private var lastMapResetTs = 0L

    fun analyze(
        hsvFrame: Mat,
        hud: HudMetrics,
        config: SkpConfig,
        nowMs: Long
    ): MinimapGuidance {
        if (hud.isDarkLoading || hud.inTown || hud.inCutsceneOrMenu) {
            return MinimapGuidance(
                minimapVisible = false,
                mapGenerationId = mapLearner.mapGenerationId,
                exploredCells = 0
            )
        }

        val roi = HudAndStateAnalyzer.submat(hsvFrame, config.rois.minimap)
            ?: return MinimapGuidance(minimapVisible = false, mapGenerationId = mapLearner.mapGenerationId)

        try {
            val mw = roi.cols()
            val mh = roi.rows()
            if (mw < 16 || mh < 16) {
                return MinimapGuidance(minimapVisible = false, mapGenerationId = mapLearner.mapGenerationId)
            }

            // Copy HSV ROI into managed byte buffer in ONE fast JNI call (~0.04ms)
            val neededBytes = mw * mh * 3
            if (hsvBuf.size < neededBytes) {
                hsvBuf = ByteArray(neededBytes)
            }
            roi.get(0, 0, hsvBuf)

            // 1. Self-calibrate walkable floor brightness from inner ring around player (center of minimap)
            val cx = mw / 2
            val cy = mh / 2
            val ringV = IntArray(64)
            var ringCount = 0
            val ringH = IntArray(64)
            val ringS = IntArray(64)
            val rMinSq = 4
            val rMaxSq = 25
            for (y in (cy - 5).coerceAtLeast(1)..(cy + 5).coerceAtMost(mh - 2)) {
                for (x in (cx - 5).coerceAtLeast(1)..(cx + 5).coerceAtMost(mw - 2)) {
                    val dSq = (x - cx) * (x - cx) + (y - cy) * (y - cy)
                    if (dSq in rMinSq..rMaxSq && ringCount < ringV.size) {
                        val off = (y * mw + x) * 3
                        ringH[ringCount] = hsvBuf[off].toInt() and 0xFF
                        ringS[ringCount] = hsvBuf[off + 1].toInt() and 0xFF
                        ringV[ringCount] = hsvBuf[off + 2].toInt() and 0xFF
                        ringCount++
                    }
                }
            }
            if (ringCount < 6) {
                return MinimapGuidance(minimapVisible = false, mapGenerationId = mapLearner.mapGenerationId)
            }

            Arrays.sort(ringV, 0, ringCount)
            Arrays.sort(ringH, 0, ringCount)
            Arrays.sort(ringS, 0, ringCount)
            val floorV = ringV[(ringCount * 60 / 100).coerceIn(0, ringCount - 1)]
            val floorH = ringH[ringCount / 2]
            val floorS = ringS[ringCount / 2]

            // If minimap center is dark (bag/menu open or cutscene), minimap is not visible
            if (floorV < 70) {
                return MinimapGuidance(minimapVisible = false, mapGenerationId = mapLearner.mapGenerationId)
            }

            val vThresh = (floorV - 38).coerceAtLeast(62)

            // 2. Flood-fill walkable connected component starting from player at minimap center
            val totalPx = mw * mh
            val walkMask = BooleanArray(totalPx)
            val wallMask = BooleanArray(totalPx)
            if (floodQueue.size < totalPx) {
                floodQueue = IntArray(totalPx)
            }

            val topRightCutX = (mw * 0.74f).toInt()
            val topRightCutY = (mh * 0.24f).toInt()

            var qHead = 0
            var qTail = 0
            for (dy in -1..1) {
                for (dx in -1..1) {
                    val nx = cx + dx
                    val ny = cy + dy
                    if (nx in 0 until mw && ny in 0 until mh) {
                        val idx = ny * mw + nx
                        if (!walkMask[idx]) {
                            walkMask[idx] = true
                            floodQueue[qTail++] = idx
                        }
                    }
                }
            }

            var walkPxCount = qTail
            while (qHead < qTail) {
                val cur = floodQueue[qHead++]
                val x = cur % mw
                val y = cur / mw

                val nxs = intArrayOf(x + 1, x - 1, x, x)
                val nys = intArrayOf(y, y, y + 1, y - 1)
                for (k in 0 until 4) {
                    val nx = nxs[k]
                    val ny = nys[k]
                    if (nx !in 0 until mw || ny !in 0 until mh) continue
                    if (nx >= topRightCutX && ny <= topRightCutY) continue
                    val nIdx = ny * mw + nx
                    if (walkMask[nIdx]) continue
                    val off = nIdx * 3
                    val v = hsvBuf[off + 2].toInt() and 0xFF
                    if (v >= vThresh) {
                        walkMask[nIdx] = true
                        walkPxCount++
                        floodQueue[qTail++] = nIdx
                    } else {
                        wallMask[nIdx] = true
                    }
                }
            }

            val walkRatio = walkPxCount.toFloat() / totalPx.toFloat()
            val minimapVisible = walkRatio in 0.03f..0.98f
            if (!minimapVisible) {
                return MinimapGuidance(minimapVisible = false, mapGenerationId = mapLearner.mapGenerationId)
            }

            // Mark remaining non-walkable dark pixels outside top-right icon as walls/void
            for (y in 0 until mh) {
                for (x in 0 until mw) {
                    if (x >= topRightCutX && y <= topRightCutY) continue
                    val idx = y * mw + x
                    if (!walkMask[idx]) {
                        val v = hsvBuf[idx * 3 + 2].toInt() and 0xFF
                        if (v < vThresh) wallMask[idx] = true
                    }
                }
            }

            // 3. Keyframe-anchored visual odometry on minimap V channel
            val cellScale = (mw / 32f).coerceIn(1.0f, 2.5f)
            val (deltaPlayerPxX, deltaPlayerPxY, corrScore) = trackMinimapOdometry(roi, mw, mh, nowMs)

            // Detect sudden brand-new floor render (e.g. instant portal warp without black loading screen)
            if (corrScore in 0f..0.32f && nowMs - lastMapResetTs > 2500L) {
                lowCorrStreak++
                if (lowCorrStreak >= 3) {
                    notifyNewMapRender(nowMs)
                    lowCorrStreak = 0
                }
            } else {
                lowCorrStreak = 0
            }

            // 4. Detect salient Boss (red) & Portal/Objective (gold/cyan) markers excluding learned floor hue
            val bossRel = findMarkerRelCells(
                mw, mh, cx, cy, topRightCutX, topRightCutY, cellScale,
                floorH, floorS, isBoss = true
            )
            val portalRel = findMarkerRelCells(
                mw, mh, cx, cy, topRightCutX, topRightCutY, cellScale,
                floorH, floorS, isBoss = false
            )

            // 5. Fuse observation into OnlineMapLearner and compute BFS shortest-path corridor direction
            mapLearner.updateObservation(
                deltaPlayerCellsX = deltaPlayerPxX / cellScale,
                deltaPlayerCellsY = deltaPlayerPxY / cellScale,
                localWalkMask = walkMask,
                localW = mw,
                localH = mh,
                cellScale = cellScale,
                localWallMask = wallMask,
                bossRelCells = bossRel,
                portalRelCells = portalRel,
                nowMs = nowMs
            )

            val plan = mapLearner.planNextMove(nowMs)
            return MinimapGuidance(
                dirX = plan.dirX,
                dirY = plan.dirY,
                targetType = plan.targetType,
                playerPosX = 0.5f,
                playerPosY = 0.5f,
                movementDeltaPx = reportedWindowDeltaPx,
                minimapVisible = true,
                mapGenerationId = plan.mapGenerationId,
                exploredCells = plan.exploredCells,
                frontierCount = plan.frontierCount,
                learnedObstacles = plan.learnedObstacles,
                pathConfidence = plan.confidence
            )
        } finally {
            roi.release()
        }
    }

    /** Called when entering a new dungeon floor, exiting loading screen, or leaving town. */
    fun notifyNewMapRender(nowMs: Long) {
        mapLearner.resetForNewMap(nowMs)
        resetOdometry()
        lastMapResetTs = nowMs
    }

    /** Called by ReflexAndStuckGuard when joystick pushed but minimap odometry shows zero progress. */
    fun onWallStuck(joyDx: Float, joyDy: Float, nowMs: Long) {
        mapLearner.markObstacleAhead(joyDx, joyDy, nowMs)
    }

    /** Called when combat ends so temporarily locked arena room doors become passable again. */
    fun onCombatCleared() {
        mapLearner.clearTemporaryObstacles()
    }

    fun resetTracking() {
        resetOdometry()
    }

    fun release() {
        resetOdometry()
        curGray?.release()
        curGray = null
        matchResult?.release()
        matchResult = null
    }

    private fun resetOdometry() {
        keyframeGray?.release()
        keyframeGray = null
        lowCorrStreak = 0
        accumMovePx = 0f
        reportedWindowDeltaPx = 0f
        lastWindowTs = 0L
    }

    private fun trackMinimapOdometry(roiHsv: Mat, mw: Int, mh: Int, nowMs: Long): Triple<Float, Float, Float> {
        val gray = curGray ?: Mat().also { curGray = it }
        Core.extractChannel(roiHsv, gray, 2)

        // Neutralize static center player arrow & top-right expand badge so they never lock shift to (0,0)
        val meanV = Core.mean(gray).`val`[0]
        val cx = mw / 2
        val cy = mh / 2
        val arrowR = (mw / 10).coerceIn(2, 4)
        Imgproc.rectangle(
            gray,
            Point((cx - arrowR).toDouble(), (cy - arrowR).toDouble()),
            Point((cx + arrowR).toDouble(), (cy + arrowR).toDouble()),
            Scalar(meanV),
            -1
        )
        Imgproc.rectangle(
            gray,
            Point((mw * 0.72).toDouble(), 0.0),
            Point((mw - 1).toDouble(), (mh * 0.26).toDouble()),
            Scalar(meanV),
            -1
        )

        val kf = keyframeGray
        if (kf == null || kf.cols() != mw || kf.rows() != mh) {
            keyframeGray?.release()
            keyframeGray = gray.clone()
            lastWindowTs = nowMs
            accumMovePx = 0f
            return Triple(0f, 0f, 1f)
        }

        val margin = (minOf(mw, mh) / 6).coerceIn(3, 6)
        val tplW = mw - margin * 2
        val tplH = mh - margin * 2
        if (tplW < 6 || tplH < 6) {
            return Triple(0f, 0f, 1f)
        }

        val tpl = kf.submat(Rect(margin, margin, tplW, tplH))
        val res = matchResult ?: Mat().also { matchResult = it }
        try {
            Imgproc.matchTemplate(gray, tpl, res, Imgproc.TM_CCOEFF_NORMED)
            val mm = Core.minMaxLoc(res)
            val maxVal = mm.maxVal.toFloat()
            val mapShiftX = (mm.maxLoc.x - margin).toFloat()
            val mapShiftY = (mm.maxLoc.y - margin).toFloat()

            // Minimap scrolls opposite to player movement
            val playerMoveX = -mapShiftX
            val playerMoveY = -mapShiftY
            val dist = hypot(playerMoveX.toDouble(), playerMoveY.toDouble()).toFloat()

            var committedDx = 0f
            var committedDy = 0f
            if (maxVal >= 0.42f && dist >= 1.5f) {
                committedDx = playerMoveX
                committedDy = playerMoveY
                accumMovePx += dist
                // Re-anchor keyframe to avoid quantization drift
                keyframeGray?.release()
                keyframeGray = gray.clone()
            } else if (nowMs - lastWindowTs >= 450L) {
                // Report live sub-threshold movement over 450ms window for wall-stuck guard
                val windowMove = accumMovePx + if (maxVal >= 0.42f) dist else 0f
                reportedWindowDeltaPx = windowMove
                accumMovePx = 0f
                lastWindowTs = nowMs
                if (maxVal >= 0.42f && dist >= 0.8f) {
                    committedDx = playerMoveX
                    committedDy = playerMoveY
                    keyframeGray?.release()
                    keyframeGray = gray.clone()
                }
            }

            if (accumMovePx > reportedWindowDeltaPx && nowMs - lastWindowTs < 450L) {
                reportedWindowDeltaPx = accumMovePx
            }

            return Triple(committedDx, committedDy, maxVal)
        } finally {
            tpl.release()
        }
    }

    private fun findMarkerRelCells(
        mw: Int,
        mh: Int,
        cx: Int,
        cy: Int,
        topRightCutX: Int,
        topRightCutY: Int,
        cellScale: Float,
        floorH: Int,
        floorS: Int,
        isBoss: Boolean
    ): Pair<Float, Float>? {
        var sumX = 0f
        var sumY = 0f
        var count = 0
        for (y in 2 until mh - 2) {
            for (x in 2 until mw - 2) {
                if (x >= topRightCutX && y <= topRightCutY) continue
                // Exclude player center arrow
                if (abs(x - cx) <= 2 && abs(y - cy) <= 2) continue
                val off = (y * mw + x) * 3
                val h = hsvBuf[off].toInt() and 0xFF
                val s = hsvBuf[off + 1].toInt() and 0xFF
                val v = hsvBuf[off + 2].toInt() and 0xFF

                val match = if (isBoss) {
                    // Vivid red boss skull/icon, strictly distinct from floor hue if floor is reddish
                    val isRed = (h <= 9 || h >= 170) && s >= 150 && v >= 135
                    val floorIsRed = floorS >= 90 && (floorH <= 15 || floorH >= 164)
                    isRed && !floorIsRed
                } else {
                    // Vivid gold or bright cyan portal/objective marker (never matches purple/gray floor!)
                    val isGold = (h in 16..32) && s >= 145 && v >= 165
                    val isCyan = (h in 84..102) && s >= 145 && v >= 170
                    val diffFromFloor = floorS < 80 || abs(h - floorH) > 18
                    (isGold || isCyan) && diffFromFloor
                }

                if (match) {
                    sumX += (x - cx)
                    sumY += (y - cy)
                    count++
                }
            }
        }
        val minPx = if (mw >= 40) 5 else 3
        if (count < minPx || count > (mw * mh) / 6) return null
        val relPxX = sumX / count
        val relPxY = sumY / count
        return (relPxX / cellScale) to (relPxY / cellScale)
    }
}
