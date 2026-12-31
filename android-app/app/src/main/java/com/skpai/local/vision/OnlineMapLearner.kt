package com.skpai.local.vision

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.roundToInt

data class PlannedMapMove(
    val dirX: Float,
    val dirY: Float,
    val targetType: NavTargetType,
    val mapGenerationId: Int,
    val exploredCells: Int,
    val frontierCount: Int,
    val learnedObstacles: Int,
    val confidence: Float
)

/**
 * Online Per-Map 2D SLAM Grid + BFS Corridor Pathfinding + Online Obstacle Learning.
 *
 * Automatically resets whenever a brand-new procedurally generated dungeon map renders,
 * stitches newly revealed walkable corridors from SKP's player-centered minimap in real time,
 * remembers visited rooms so the bot never loops endlessly, marks dynamic obstacles when stuck,
 * and computes shortest collision-free corridor waypoints via BFS.
 *
 * Pure Kotlin (zero Android/OpenCV deps) so every pathfinding & learning edge case is unit-tested on JVM.
 */
class OnlineMapLearner(
    val gridSize: Int = 96
) {
    companion object {
        const val CELL_UNKNOWN: Byte = 0
        const val CELL_WALKABLE: Byte = 1
        const val CELL_WALL: Byte = 2
        const val CELL_VISITED: Byte = 3
        const val CELL_OBSTACLE: Byte = 4

        private const val OBSTACLE_TTL_MS = 18_000L
        private const val MARKER_MEMORY_MS = 6_000L
        private const val LOOKAHEAD_STEPS = 5
    }

    private val totalCells = gridSize * gridSize
    private val cells = ByteArray(totalCells)
    private val visitCount = IntArray(totalCells)
    private val obstacleExpiryMs = LongArray(totalCells)

    // Reusable BFS buffers (zero GC allocation per frame)
    private val bfsQueue = IntArray(totalCells)
    private val bfsDist = IntArray(totalCells)
    private val bfsParent = IntArray(totalCells)

    var mapGenerationId: Int = 1
        private set

    var playerX: Float = gridSize / 2f
        private set

    var playerY: Float = gridSize / 2f
        private set

    private var lastDirX: Float = 0.707f
    private var lastDirY: Float = -0.707f
    private var bossPosX: Float = -1f
    private var bossPosY: Float = -1f
    private var bossSeenMs: Long = 0L
    private var portalPosX: Float = -1f
    private var portalPosY: Float = -1f
    private var portalSeenMs: Long = 0L
    private var exploredCountCache: Int = 0
    private var activeObstaclesCache: Int = 0

    fun resetForNewMap(nowMs: Long = 0L) {
        mapGenerationId++
        cells.fill(CELL_UNKNOWN)
        visitCount.fill(0)
        obstacleExpiryMs.fill(0L)
        playerX = gridSize / 2f
        playerY = gridSize / 2f
        bossPosX = -1f
        bossPosY = -1f
        bossSeenMs = 0L
        portalPosX = -1f
        portalPosY = -1f
        portalSeenMs = 0L
        exploredCountCache = 0
        activeObstaclesCache = 0
        // Mark starting tile under player as visited
        markVisitedDisk(playerX, playerY, 2.2f)
    }

    /**
     * Fuses a newly observed player-centered minimap frame into the online 2D map grid.
     *
     * @param deltaPlayerCellsX Player movement in grid cells since previous update (odometry)
     * @param deltaPlayerCellsY Player movement in grid cells since previous update (odometry)
     * @param localWalkMask Flattened [localH * localW] mask of walkable floor connected to minimap center
     * @param localWallMask Optional flattened [localH * localW] mask of dark void/wall pixels
     * @param cellScale Minimap pixels per grid cell (e.g. 1.5f on 50x47 live minimap)
     * @param bossRelCells Optional Boss marker offset (dxCells, dyCells) relative to player
     * @param portalRelCells Optional Portal/Objective offset (dxCells, dyCells) relative to player
     */
    fun updateObservation(
        deltaPlayerCellsX: Float,
        deltaPlayerCellsY: Float,
        localWalkMask: BooleanArray,
        localW: Int,
        localH: Int,
        cellScale: Float = 1.5f,
        localWallMask: BooleanArray? = null,
        bossRelCells: Pair<Float, Float>? = null,
        portalRelCells: Pair<Float, Float>? = null,
        nowMs: Long = 0L
    ) {
        val clampedDx = deltaPlayerCellsX.coerceIn(-6f, 6f)
        val clampedDy = deltaPlayerCellsY.coerceIn(-6f, 6f)
        playerX += clampedDx
        playerY += clampedDy

        // Recenter grid smoothly if player explores close to map array border
        maybeRecenterGrid()

        // Expire old learned temporary obstacles (e.g. locked arena doors after clearing a wave)
        expireObstacles(nowMs)

        val invScale = 1f / cellScale.coerceAtLeast(0.5f)
        val halfW = localW / 2f
        val halfH = localH / 2f

        for (ly in 0 until localH) {
            val rowOff = ly * localW
            val gy = (playerY + (ly - halfH) * invScale).roundToInt()
            if (gy !in 1 until gridSize - 1) continue
            for (lx in 0 until localW) {
                val gx = (playerX + (lx - halfW) * invScale).roundToInt()
                if (gx !in 1 until gridSize - 1) continue
                val idx = gy * gridSize + gx
                val cur = cells[idx]
                if (localWalkMask[rowOff + lx]) {
                    if (cur == CELL_UNKNOWN || cur == CELL_WALL) {
                        cells[idx] = CELL_WALKABLE
                    }
                } else if (localWallMask == null || localWallMask[rowOff + lx]) {
                    // Never overwrite already-visited ground or live obstacles with transient minimap noise
                    if (cur == CELL_UNKNOWN) {
                        cells[idx] = CELL_WALL
                    }
                }
            }
        }

        // Record player's visited footprint so bot remembers explored rooms on this procedural map
        markVisitedDisk(playerX, playerY, 2.8f)

        if (bossRelCells != null) {
            bossPosX = (playerX + bossRelCells.first).coerceIn(2f, (gridSize - 3).toFloat())
            bossPosY = (playerY + bossRelCells.second).coerceIn(2f, (gridSize - 3).toFloat())
            bossSeenMs = nowMs
        }
        if (portalRelCells != null) {
            portalPosX = (playerX + portalRelCells.first).coerceIn(2f, (gridSize - 3).toFloat())
            portalPosY = (playerY + portalRelCells.second).coerceIn(2f, (gridSize - 3).toFloat())
            portalSeenMs = nowMs
        }

        recountStats()
    }

    /**
     * Called when wall-stuck guard detects zero movement while pushing joystick in (joyDx, joyDy).
     * Learns an obstacle patch ahead of the player so BFS instantly routes around pillars/fences/dead-ends.
     */
    fun markObstacleAhead(joyDx: Float, joyDy: Float, nowMs: Long) {
        val mag = hypot(joyDx.toDouble(), joyDy.toDouble()).toFloat()
        if (mag < 0.1f) return
        val ux = joyDx / mag
        val uy = joyDy / mag
        val cx = (playerX + ux * 2.6f).roundToInt()
        val cy = (playerY + uy * 2.6f).roundToInt()
        val px = playerX.roundToInt()
        val py = playerY.roundToInt()
        for (dy in -1..1) {
            for (dx in -1..1) {
                val gx = cx + dx
                val gy = cy + dy
                if (gx !in 1 until gridSize - 1 || gy !in 1 until gridSize - 1) continue
                // Never block player's own standing tile
                if (abs(gx - px) <= 1 && abs(gy - py) <= 1) continue
                val idx = gy * gridSize + gx
                cells[idx] = CELL_OBSTACLE
                obstacleExpiryMs[idx] = nowMs + OBSTACLE_TTL_MS
            }
        }
        recountStats()
    }

    /** Clears temporary learned obstacles (e.g. when a locked combat room finishes and gates unlock). */
    fun clearTemporaryObstacles() {
        for (i in 0 until totalCells) {
            if (cells[i] == CELL_OBSTACLE) {
                cells[i] = CELL_WALKABLE
                obstacleExpiryMs[i] = 0L
            }
        }
        activeObstaclesCache = 0
    }

    fun getCell(gx: Int, gy: Int): Byte {
        if (gx !in 0 until gridSize || gy !in 0 until gridSize) return CELL_WALL
        return cells[gy * gridSize + gx]
    }

    /**
     * Plans the optimal collision-free movement direction along the currently learned procedural map.
     * Priority: Boss -> Portal -> Nearest/Best Unvisited Frontier -> Least-Visited Backtrack -> Momentum sweep.
     */
    fun planNextMove(nowMs: Long): PlannedMapMove {
        expireObstacles(nowMs)

        val startX = playerX.roundToInt().coerceIn(1, gridSize - 2)
        val startY = playerY.roundToInt().coerceIn(1, gridSize - 2)
        val startIdx = startY * gridSize + startX

        // Ensure start cell is passable for BFS
        if (!isPassable(cells[startIdx])) {
            cells[startIdx] = CELL_VISITED
        }

        // 8-connected BFS across the learned map
        bfsDist.fill(-1)
        bfsParent.fill(-1)
        var head = 0
        var tail = 0
        bfsQueue[tail++] = startIdx
        bfsDist[startIdx] = 0

        val dxs = intArrayOf(1, -1, 0, 0, 1, 1, -1, -1)
        val dys = intArrayOf(0, 0, 1, -1, 1, -1, 1, -1)

        var frontierCount = 0
        var bestFrontierIdx = -1
        var bestFrontierScore = Float.NEGATIVE_INFINITY

        var bestBacktrackIdx = -1
        var bestBacktrackScore = Float.NEGATIVE_INFINITY

        while (head < tail) {
            val curIdx = bfsQueue[head++]
            val cx = curIdx % gridSize
            val cy = curIdx / gridSize
            val d = bfsDist[curIdx]

            if (d >= 2) {
                val cellState = cells[curIdx]
                val touchesUnknown = hasNeighborOfType(cx, cy, CELL_UNKNOWN)
                val touchesWall = hasWallNeighbor(cx, cy)
                val vx = (cx - startX).toFloat()
                val vy = (cy - startY).toFloat()
                val vLen = hypot(vx.toDouble(), vy.toDouble()).toFloat().coerceAtLeast(1f)
                val momentum = ((vx / vLen) * lastDirX + (vy / vLen) * lastDirY)

                if (cellState == CELL_WALKABLE) {
                    frontierCount++
                    var score = 12f - 0.42f * d + 3.2f * momentum
                    if (touchesUnknown) score += 9.5f
                    if (!touchesWall) score += 3.0f
                    if (score > bestFrontierScore) {
                        bestFrontierScore = score
                        bestFrontierIdx = curIdx
                    }
                } else if (cellState == CELL_VISITED && d >= 3) {
                    // Backtrack candidate (prefer least-visited cells that touch unexplored fog or extend far)
                    val vc = visitCount[curIdx].coerceAtMost(200)
                    var bScore = -0.35f * vc + 0.15f * d + 2.5f * momentum
                    if (touchesUnknown) bScore += 10.0f
                    if (!touchesWall) bScore += 2.0f
                    if (bScore > bestBacktrackScore) {
                        bestBacktrackScore = bScore
                        bestBacktrackIdx = curIdx
                    }
                }
            }

            if (d >= 52) continue

            for (dir in 0 until 8) {
                val nx = cx + dxs[dir]
                val ny = cy + dys[dir]
                if (nx !in 1 until gridSize - 1 || ny !in 1 until gridSize - 1) continue
                val nIdx = ny * gridSize + nx
                if (bfsDist[nIdx] != -1) continue
                if (!isPassable(cells[nIdx])) continue
                // Prevent diagonal corner-cutting through two adjacent walls
                if (dir >= 4) {
                    if (!isPassable(cells[cy * gridSize + nx]) || !isPassable(cells[ny * gridSize + cx])) {
                        continue
                    }
                }
                bfsDist[nIdx] = d + 1
                bfsParent[nIdx] = curIdx
                bfsQueue[tail++] = nIdx
            }
        }

        // Priority 1: Boss marker if recently observed and reachable (or closest reachable cell to it)
        if (bossPosX >= 0f && nowMs - bossSeenMs <= MARKER_MEMORY_MS) {
            val bossTarget = findClosestReachableTo(bossPosX.roundToInt(), bossPosY.roundToInt(), tail)
            if (bossTarget != -1 && bossTarget != startIdx) {
                val (dx, dy) = extractLookaheadDir(startIdx, bossTarget)
                return finishMove(dx, dy, NavTargetType.BOSS, frontierCount, 0.95f)
            }
        }

        // Priority 2: Portal / Objective marker if recently observed
        if (portalPosX >= 0f && nowMs - portalSeenMs <= MARKER_MEMORY_MS) {
            val portalTarget = findClosestReachableTo(portalPosX.roundToInt(), portalPosY.roundToInt(), tail)
            if (portalTarget != -1 && portalTarget != startIdx) {
                val (dx, dy) = extractLookaheadDir(startIdx, portalTarget)
                return finishMove(dx, dy, NavTargetType.PORTAL, frontierCount, 0.90f)
            }
        }

        // Priority 3: Best unvisited frontier corridor on the newly rendered map
        if (bestFrontierIdx != -1) {
            val (dx, dy) = extractLookaheadDir(startIdx, bestFrontierIdx)
            return finishMove(dx, dy, NavTargetType.FRONTIER, frontierCount, 0.85f)
        }

        // Priority 4: Backtrack out of cleared dead-end room via least-visited reachable cell
        if (bestBacktrackIdx != -1) {
            val (dx, dy) = extractLookaheadDir(startIdx, bestBacktrackIdx)
            return finishMove(dx, dy, NavTargetType.BACKTRACK, 0, 0.65f)
        }

        // Fallback: keep current momentum vector
        return finishMove(lastDirX, lastDirY, NavTargetType.FRONTIER, 0, 0.30f)
    }

    private fun findClosestReachableTo(tx: Int, ty: Int, reachableCount: Int): Int {
        val clampedX = tx.coerceIn(1, gridSize - 2)
        val clampedY = ty.coerceIn(1, gridSize - 2)
        val exact = clampedY * gridSize + clampedX
        if (bfsDist[exact] >= 0) return exact

        var bestIdx = -1
        var bestDistSq = Int.MAX_VALUE
        for (i in 0 until reachableCount) {
            val idx = bfsQueue[i]
            val rx = idx % gridSize
            val ry = idx / gridSize
            val dSq = (rx - clampedX) * (rx - clampedX) + (ry - clampedY) * (ry - clampedY)
            if (dSq < bestDistSq) {
                bestDistSq = dSq
                bestIdx = idx
            }
        }
        return bestIdx
    }

    private fun extractLookaheadDir(startIdx: Int, targetIdx: Int): Pair<Float, Float> {
        val path = ArrayList<Int>(32)
        var cur = targetIdx
        while (cur != -1 && cur != startIdx && path.size < 128) {
            path.add(cur)
            cur = bfsParent[cur]
        }
        if (path.isEmpty()) return lastDirX to lastDirY
        path.reverse()
        val pick = path[(LOOKAHEAD_STEPS - 1).coerceAtMost(path.lastIndex)]
        val px = pick % gridSize
        val py = pick / gridSize
        val sx = startIdx % gridSize
        val sy = startIdx / gridSize
        val dx = (px - sx).toFloat()
        val dy = (py - sy).toFloat()
        val len = hypot(dx.toDouble(), dy.toDouble()).toFloat().coerceAtLeast(1e-3f)
        return (dx / len) to (dy / len)
    }

    private fun finishMove(
        dx: Float,
        dy: Float,
        type: NavTargetType,
        frontierCount: Int,
        confidence: Float
    ): PlannedMapMove {
        val len = hypot(dx.toDouble(), dy.toDouble()).toFloat()
        val nx = if (len > 1e-3f) dx / len else lastDirX
        val ny = if (len > 1e-3f) dy / len else lastDirY
        lastDirX = nx
        lastDirY = ny
        return PlannedMapMove(
            dirX = nx,
            dirY = ny,
            targetType = type,
            mapGenerationId = mapGenerationId,
            exploredCells = exploredCountCache,
            frontierCount = frontierCount,
            learnedObstacles = activeObstaclesCache,
            confidence = confidence
        )
    }

    private fun isPassable(state: Byte): Boolean =
        state == CELL_WALKABLE || state == CELL_VISITED

    private fun hasNeighborOfType(x: Int, y: Int, type: Byte): Boolean {
        return cells[y * gridSize + (x + 1)] == type ||
            cells[y * gridSize + (x - 1)] == type ||
            cells[(y + 1) * gridSize + x] == type ||
            cells[(y - 1) * gridSize + x] == type
    }

    private fun hasWallNeighbor(x: Int, y: Int): Boolean {
        val r = cells[y * gridSize + (x + 1)]
        val l = cells[y * gridSize + (x - 1)]
        val d = cells[(y + 1) * gridSize + x]
        val u = cells[(y - 1) * gridSize + x]
        return r == CELL_WALL || r == CELL_OBSTACLE ||
            l == CELL_WALL || l == CELL_OBSTACLE ||
            d == CELL_WALL || d == CELL_OBSTACLE ||
            u == CELL_WALL || u == CELL_OBSTACLE
    }

    private fun markVisitedDisk(cx: Float, cy: Float, radius: Float) {
        val rInt = radius.roundToInt()
        val rSq = radius * radius
        val px = cx.roundToInt()
        val py = cy.roundToInt()
        for (dy in -rInt..rInt) {
            for (dx in -rInt..rInt) {
                if (dx * dx + dy * dy > rSq) continue
                val gx = px + dx
                val gy = py + dy
                if (gx !in 1 until gridSize - 1 || gy !in 1 until gridSize - 1) continue
                val idx = gy * gridSize + gx
                if (cells[idx] != CELL_OBSTACLE) {
                    cells[idx] = CELL_VISITED
                    if (dx * dx + dy * dy <= 4) {
                        visitCount[idx] = (visitCount[idx] + 1).coerceAtMost(1000)
                    }
                }
            }
        }
    }

    private fun expireObstacles(nowMs: Long) {
        if (nowMs <= 0L) return
        for (i in 0 until totalCells) {
            if (cells[i] == CELL_OBSTACLE && nowMs >= obstacleExpiryMs[i]) {
                cells[i] = CELL_WALKABLE
                obstacleExpiryMs[i] = 0L
            }
        }
    }

    private fun maybeRecenterGrid() {
        val margin = 12f
        val shiftX = when {
            playerX < margin -> 24
            playerX > gridSize - margin -> -24
            else -> 0
        }
        val shiftY = when {
            playerY < margin -> 24
            playerY > gridSize - margin -> -24
            else -> 0
        }
        if (shiftX == 0 && shiftY == 0) return

        val newCells = ByteArray(totalCells)
        val newVisits = IntArray(totalCells)
        val newExpiry = LongArray(totalCells)
        for (y in 0 until gridSize) {
            val ny = y + shiftY
            if (ny !in 0 until gridSize) continue
            for (x in 0 until gridSize) {
                val nx = x + shiftX
                if (nx !in 0 until gridSize) continue
                val oldIdx = y * gridSize + x
                val newIdx = ny * gridSize + nx
                newCells[newIdx] = cells[oldIdx]
                newVisits[newIdx] = visitCount[oldIdx]
                newExpiry[newIdx] = obstacleExpiryMs[oldIdx]
            }
        }
        System.arraycopy(newCells, 0, cells, 0, totalCells)
        System.arraycopy(newVisits, 0, visitCount, 0, totalCells)
        System.arraycopy(newExpiry, 0, obstacleExpiryMs, 0, totalCells)

        playerX += shiftX
        playerY += shiftY
        if (bossPosX >= 0f) {
            bossPosX = (bossPosX + shiftX).coerceIn(1f, (gridSize - 2).toFloat())
            bossPosY = (bossPosY + shiftY).coerceIn(1f, (gridSize - 2).toFloat())
        }
        if (portalPosX >= 0f) {
            portalPosX = (portalPosX + shiftX).coerceIn(1f, (gridSize - 2).toFloat())
            portalPosY = (portalPosY + shiftY).coerceIn(1f, (gridSize - 2).toFloat())
        }
    }

    private fun recountStats() {
        var explored = 0
        var obstacles = 0
        for (i in 0 until totalCells) {
            val c = cells[i]
            if (c == CELL_WALKABLE || c == CELL_VISITED) explored++
            else if (c == CELL_OBSTACLE) obstacles++
        }
        exploredCountCache = explored
        activeObstaclesCache = obstacles
    }
}
