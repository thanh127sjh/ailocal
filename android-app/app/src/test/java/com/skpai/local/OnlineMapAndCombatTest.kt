package com.skpai.local

import com.skpai.local.brain.CombatAction
import com.skpai.local.brain.CombatTacticsEngine
import com.skpai.local.brain.MasterFsm
import com.skpai.local.config.SkpConfig
import com.skpai.local.vision.EnemyPerception
import com.skpai.local.vision.GameState
import com.skpai.local.vision.HudMetrics
import com.skpai.local.vision.MinimapGuidance
import com.skpai.local.vision.NavTargetType
import com.skpai.local.vision.OnlineMapLearner
import com.skpai.local.vision.VisionSnapshot
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class OnlineMapAndCombatTest {

    @Test
    fun onlineMapLearnerResetsOnNewMapAndRoutesAroundWalls() {
        val learner = OnlineMapLearner(gridSize = 64)
        val gen1 = learner.mapGenerationId

        // Build an L-shaped corridor: open UP (y < center), blocked RIGHT (wall at x > center+2),
        // then turns RIGHT further north -> BFS must steer UP first (not straight right into the wall!)
        val w = 31
        val h = 31
        val cx = w / 2
        val cy = h / 2
        val walk = BooleanArray(w * h)
        val wall = BooleanArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val verticalCorridor = (x in (cx - 2)..(cx + 2)) && (y in 4..(cy + 2))
                val topRightBranch = (y in 4..8) && (x in (cx - 2)..(w - 3))
                if (verticalCorridor || topRightBranch) {
                    walk[y * w + x] = true
                } else {
                    wall[y * w + x] = true
                }
            }
        }

        learner.updateObservation(
            deltaPlayerCellsX = 0f,
            deltaPlayerCellsY = 0f,
            localWalkMask = walk,
            localW = w,
            localH = h,
            cellScale = 1.0f,
            localWallMask = wall,
            nowMs = 1000L
        )
        val plan = learner.planNextMove(1000L)
        assertEquals(NavTargetType.FRONTIER, plan.targetType)
        assertTrue("Expected upward steering along corridor (dirY < -0.5), got (${plan.dirX}, ${plan.dirY})", plan.dirY < -0.5f)

        // Simulate wall-stuck pushing upward -> learner paints obstacle ahead and reroutes!
        learner.markObstacleAhead(0f, -1f, 2000L)
        assertTrue(learner.planNextMove(2000L).learnedObstacles > 0)

        // Reset when a brand-new procedural map renders
        learner.resetForNewMap(3000L)
        assertNotEquals(gen1, learner.mapGenerationId)
        assertEquals(32f, learner.playerX, 0.01f)
        assertEquals(32f, learner.playerY, 0.01f)
    }

    @Test
    fun onlineMapLearnerPrioritizesPortalAndBossOverFrontier() {
        val learner = OnlineMapLearner(gridSize = 64)
        val w = 25
        val h = 25
        val walk = BooleanArray(w * h) { true }

        // Portal sits to the left (-8, 0)
        learner.updateObservation(
            deltaPlayerCellsX = 0f,
            deltaPlayerCellsY = 0f,
            localWalkMask = walk,
            localW = w,
            localH = h,
            cellScale = 1.0f,
            portalRelCells = -8f to 0f,
            nowMs = 1000L
        )
        val portalMove = learner.planNextMove(1000L)
        assertEquals(NavTargetType.PORTAL, portalMove.targetType)
        assertTrue(portalMove.dirX < -0.7f)

        // Boss appears downward (0, +8) -> overrides Portal
        learner.updateObservation(
            deltaPlayerCellsX = 0f,
            deltaPlayerCellsY = 0f,
            localWalkMask = walk,
            localW = w,
            localH = h,
            cellScale = 1.0f,
            bossRelCells = 0f to 8f,
            portalRelCells = -8f to 0f,
            nowMs = 1500L
        )
        val bossMove = learner.planNextMove(1500L)
        assertEquals(NavTargetType.BOSS, bossMove.targetType)
        assertTrue(bossMove.dirY > 0.7f)
    }

    @Test
    fun combatTacticsGapClosesRotatesSkillsAndAttacksWhenNeuralIsIdle() {
        val tactics = CombatTacticsEngine()

        // Far enemy to the right (dist = 0.35), neural predicts IDLE -> must gap-close right & dash!
        val farEnemy = EnemyPerception(
            detected = true,
            enemyCount = 2,
            nearestNormX = 0.85f,
            nearestNormY = 0.50f,
            dirX = 1f,
            dirY = 0f,
            distNorm = 0.35f,
            hasLocalizedTarget = true
        )
        val snap1 = VisionSnapshot(
            timestampMs = 2000L,
            hud = HudMetrics(hpRatio = 0.85f, mpRatio = 0.80f, inDungeon = true),
            minimap = MinimapGuidance(minimapVisible = true),
            bestLoot = null,
            enemy = farEnemy
        )
        val act1 = tactics.decide(CombatAction.IDLE, snap1, 2000L)
        assertTrue("Expected approach toward far enemy (dx > 0.6), got ${act1.joyDx}", act1.joyDx > 0.6f)
        assertTrue("Expected Dash gap-close", act1.buttonFlags[5])

        // Close enemy right after dash -> casts Skill 1 (index 1)
        val closeEnemy = farEnemy.copy(nearestNormX = 0.64f, distNorm = 0.14f)
        val snap2 = snap1.copy(timestampMs = 2200L, enemy = closeEnemy)
        val act2 = tactics.decide(CombatAction.IDLE, snap2, 2200L)
        assertTrue("Expected Skill 1 rotation cast", act2.buttonFlags[1])

        // Next tick within skill cooldown -> fires Attack (index 0)
        val snap3 = snap1.copy(timestampMs = 2400L, enemy = closeEnemy)
        val act3 = tactics.decide(CombatAction.IDLE, snap3, 2400L)
        assertTrue("Expected Attack cadence between skills", act3.buttonFlags[0])

        // Next skill window -> rotates to Skill 2 (index 2)
        val snap4 = snap1.copy(timestampMs = 2800L, enemy = closeEnemy)
        val act4 = tactics.decide(CombatAction.IDLE, snap4, 2800L)
        assertTrue("Expected Skill 2 rotation cast", act4.buttonFlags[2])
    }

    @Test
    fun masterFsmStartsSeamlesslyInsideDungeonAndNeverFalseDeathsInTown() {
        val cfg = SkpConfig()
        val fsm = MasterFsm(cfg)

        // 1. In Chillstead Town with 0 HP arc -> MUST NOT enter DEATH_RECOVERY
        val townSnap = VisionSnapshot(
            timestampMs = 1000L,
            hud = HudMetrics(hpRatio = 0.01f, inTown = true, isDeathScreenLikely = false),
            minimap = MinimapGuidance(minimapVisible = false),
            bestLoot = null
        )
        val cmdTown = fsm.step(townSnap, { CombatAction.IDLE }, false, 0L)
        assertNotEquals(GameState.DEATH_RECOVERY, cmdTown.state)

        // 2. Fresh FSM started while ALREADY inside a dungeon -> jumps directly to DUNGEON_EXPLORE
        val fsmInDungeon = MasterFsm(cfg)
        val dungeonSnap = VisionSnapshot(
            timestampMs = 2000L,
            hud = HudMetrics(hpRatio = 0.90f, mpRatio = 0.85f, inDungeon = true),
            minimap = MinimapGuidance(dirX = 0f, dirY = -1f, targetType = NavTargetType.FRONTIER, minimapVisible = true),
            bestLoot = null
        )
        val cmdDung = fsmInDungeon.step(dungeonSnap, { CombatAction.IDLE }, false, 0L)
        assertEquals(GameState.DUNGEON_EXPLORE, cmdDung.state)
        assertTrue("Expected minimap steering", cmdDung.joyDy < -0.5f)
        assertTrue("Expected proactive probe attack while exploring", cmdDung.policyButtons[0])

        // 3. Loading screen -> exits to dungeon -> triggers newMapEntered = true
        fsmInDungeon.step(
            dungeonSnap.copy(timestampMs = 3000L, hud = HudMetrics(isDarkLoading = true)),
            { CombatAction.IDLE }, false, 0L
        )
        assertEquals(GameState.LOADING, fsmInDungeon.currentState)
        val afterLoad = fsmInDungeon.step(
            dungeonSnap.copy(timestampMs = 4000L),
            { CombatAction.IDLE }, false, 0L
        )
        assertEquals(GameState.DUNGEON_EXPLORE, afterLoad.state)
        assertTrue("Expected OnlineMapLearner reset flag on new map render", afterLoad.newMapEntered)
    }
}
