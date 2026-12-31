package com.skpai.local

import com.skpai.local.brain.CombatAction
import com.skpai.local.brain.MasterFsm
import com.skpai.local.config.SkpConfig
import com.skpai.local.safety.DeviceTelemetry
import com.skpai.local.safety.Humanizer
import com.skpai.local.safety.OvernightWatchdog
import com.skpai.local.safety.ReflexAndStuckGuard
import com.skpai.local.safety.WatchdogAction
import com.skpai.local.vision.GameState
import com.skpai.local.vision.HudMetrics
import com.skpai.local.vision.LootPriority
import com.skpai.local.vision.LootTarget
import com.skpai.local.vision.MinimapGuidance
import com.skpai.local.vision.NavTargetType
import com.skpai.local.vision.VisionSnapshot
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Random

class MasterFsmAndSafetyTest {

    @Test
    fun fullCombatToRareLootToExploreTransitions() {
        val cfg = SkpConfig()
        val fsm = MasterFsm(cfg)

        // Start in TOWN -> MAP_SELECT -> DUNGEON_EXPLORE
        val townSnap = VisionSnapshot(1000L, HudMetrics(), MinimapGuidance(), null)
        assertEquals(GameState.MAP_SELECT, fsm.step(townSnap, { CombatAction.IDLE }, false, 0L).state)
        assertEquals(GameState.DUNGEON_EXPLORE, fsm.step(townSnap.copy(timestampMs = 4000L), { CombatAction.IDLE }, false, 0L).state)

        // Enemies spotted -> DUNGEON_COMBAT
        val combatSnap = VisionSnapshot(
            timestampMs = 4500L,
            hud = HudMetrics(enemyRedDensity = 0.01f),
            minimap = MinimapGuidance(minimapVisible = true),
            bestLoot = null
        )
        assertEquals(GameState.DUNGEON_COMBAT, fsm.step(combatSnap, { CombatAction.IDLE }, false, 0L).state)

        // Enemies cleared + Legendary orange drop -> LOOT_PICKUP
        val loot = LootTarget(LootPriority.LEGENDARY_ORANGE, 0.65f, 0.50f, 1f, 0f, 0.15f, false, 3)
        val lootSnap = VisionSnapshot(
            timestampMs = 6000L,
            hud = HudMetrics(enemyRedDensity = 0f),
            minimap = MinimapGuidance(minimapVisible = true),
            bestLoot = loot
        )
        val lootCmd = fsm.step(lootSnap, { CombatAction.IDLE }, false, 0L)
        assertEquals(GameState.LOOT_PICKUP, lootCmd.state)
        assertTrue(lootCmd.joyDx > 0.5f)
    }

    @Test
    fun deathAlwaysTargetsReturnTownNeverGemGuard() {
        val cfg = SkpConfig()
        val fsm = MasterFsm(cfg)
        val deathSnap = VisionSnapshot(
            timestampMs = 5000L,
            hud = HudMetrics(hpRatio = 0.01f, isDeathScreenLikely = true),
            minimap = MinimapGuidance(),
            bestLoot = null
        )
        val cmd = fsm.step(deathSnap, { CombatAction.IDLE }, false, 0L)
        assertEquals(GameState.DEATH_RECOVERY, cmd.state)
        val target = cmd.tapTarget!!
        assertEquals(cfg.controls.deathReturnTown, target)
        assertFalse(cfg.isForbiddenTap(target.x, target.y))
    }

    @Test
    fun reflexGuardTriggersHpPotionAndWallUnstick() {
        val cfg = SkpConfig()
        val guard = ReflexAndStuckGuard(cfg)
        val baseCmd = com.skpai.local.brain.BotCommand(GameState.DUNGEON_EXPLORE, joyDx = 1f, joyDy = 0f)

        val lowHpSnap = VisionSnapshot(
            timestampMs = 2000L,
            hud = HudMetrics(hpRatio = 0.30f),
            minimap = MinimapGuidance(minimapVisible = true, movementDeltaPx = 0.2f),
            bestLoot = null
        )
        val out1 = guard.apply(baseCmd, lowHpSnap)
        assertTrue(out1.triggerHpPotion)
        assertFalse(out1.unstickActive)

        // Stay stuck past 1500ms -> unstick engages and activates Dash (button index 5)
        val stuckSnap = lowHpSnap.copy(timestampMs = 3700L, hud = HudMetrics(hpRatio = 0.90f))
        val out2 = guard.apply(baseCmd, stuckSnap)
        assertTrue(out2.unstickActive)
        assertTrue(out2.command.policyButtons[5])
    }

    @Test
    fun overnightWatchdogThermalAndRestartLimit() {
        val cfg = SkpConfig()
        val wd = OvernightWatchdog(cfg)
        val pkg = cfg.targetPackage

        // Normal temperature -> 15 FPS
        val d1 = wd.evaluate(DeviceTelemetry(36.0f, 80, true), 111L, pkg, false, 1000L)
        assertEquals(WatchdogAction.NORMAL, d1.action)
        assertEquals(15, d1.targetFps)

        // Warm -> 10 FPS
        val d2 = wd.evaluate(DeviceTelemetry(40.2f, 80, true), 222L, pkg, false, 2000L)
        assertEquals(WatchdogAction.REDUCE_FPS_WARM, d2.action)
        assertEquals(10, d2.targetFps)

        // Cooldown pause with hysteresis (>=42C stays paused at 39C until <=37.5C)
        val d3 = wd.evaluate(DeviceTelemetry(42.5f, 80, true), 333L, pkg, false, 3000L)
        assertEquals(WatchdogAction.PAUSE_THERMAL_COOLDOWN, d3.action)
        val d4 = wd.evaluate(DeviceTelemetry(39.0f, 80, true), 444L, pkg, false, 4000L)
        assertEquals(WatchdogAction.PAUSE_THERMAL_COOLDOWN, d4.action)
        val d5 = wd.evaluate(DeviceTelemetry(37.0f, 80, true), 555L, pkg, false, 5000L)
        assertEquals(WatchdogAction.NORMAL, d5.action)

        // Overheat -> emergency stop
        val dHot = wd.evaluate(DeviceTelemetry(45.5f, 80, true), 666L, pkg, false, 6000L)
        assertEquals(WatchdogAction.EMERGENCY_STOP, dHot.action)

        // Crash restart cap: 3 restarts allowed, 4th within 15 min -> EMERGENCY_STOP
        val wd2 = OvernightWatchdog(cfg)
        repeat(3) { i ->
            val r = wd2.evaluate(DeviceTelemetry(35f, 90, true), 100L + i, "com.miui.home", false, 10_000L + i * 1000L)
            assertEquals(WatchdogAction.RESTART_GAME, r.action)
        }
        val r4 = wd2.evaluate(DeviceTelemetry(35f, 90, true), 105L, "com.miui.home", false, 20_000L)
        assertEquals(WatchdogAction.EMERGENCY_STOP, r4.action)
    }

    @Test
    fun humanizerJitterStaysBounded() {
        val cfg = SkpConfig()
        val hum = Humanizer(cfg, Random(42))
        repeat(50) {
            val (jx, jy) = hum.randomTapJitterPx()
            assertTrue(jx in -cfg.humanizer.tapJitterMaxPx..cfg.humanizer.tapJitterMaxPx)
            assertTrue(jy in -cfg.humanizer.tapJitterMaxPx..cfg.humanizer.tapJitterMaxPx)
            val hold = hum.randomTapHoldMs()
            assertTrue(hold in cfg.humanizer.tapHoldMinMs..cfg.humanizer.tapHoldMaxMs)
        }
    }
}
