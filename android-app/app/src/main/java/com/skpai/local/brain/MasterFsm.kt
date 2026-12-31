package com.skpai.local.brain

import com.skpai.local.config.ControlCircle
import com.skpai.local.config.SkpConfig
import com.skpai.local.vision.GameState
import com.skpai.local.vision.NavTargetType
import com.skpai.local.vision.VisionSnapshot

data class BotCommand(
    val state: GameState,
    val joyDx: Float = 0f,
    val joyDy: Float = 0f,
    val policyButtons: BooleanArray = BooleanArray(7),
    val tapTarget: ControlCircle? = null,
    val tapInteract: Boolean = false,
    val note: String = "",
    val newMapEntered: Boolean = false,
    val combatJustCleared: Boolean = false
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is BotCommand) return false
        return state == other.state &&
            joyDx == other.joyDx &&
            joyDy == other.joyDy &&
            policyButtons.contentEquals(other.policyButtons) &&
            tapTarget == other.tapTarget &&
            tapInteract == other.tapInteract &&
            note == other.note &&
            newMapEntered == other.newMapEntered &&
            combatJustCleared == other.combatJustCleared
    }

    override fun hashCode(): Int {
        var r = state.hashCode()
        r = 31 * r + joyDx.hashCode()
        r = 31 * r + joyDy.hashCode()
        r = 31 * r + policyButtons.contentHashCode()
        r = 31 * r + (tapTarget?.hashCode() ?: 0)
        r = 31 * r + tapInteract.hashCode()
        r = 31 * r + note.hashCode()
        r = 31 * r + newMapEntered.hashCode()
        r = 31 * r + combatJustCleared.hashCode()
        return r
    }
}

/**
 * End-to-end Auto-Farm Master State Machine for Soul Knight Prequel (VN).
 *
 * v0.2.0 upgrades:
 * - Seamless start-anywhere: auto-detects if already inside a dungeon when RUN is tapped (no bogus MAP_SELECT taps).
 * - Signals OnlineMapLearner via `newMapEntered` whenever a brand-new procedural floor/map renders.
 * - Uses multi-cue enemy detection (`vision.enemy.detected` + fallback density) with combat hysteresis
 *   so bright AoE flashes never prematurely abort fights.
 * - Emits periodic attack-move skirmish probes while exploring corridors so undamaged mobs get aggroed & killed.
 * - Never mistakes Chillstead Town or Boss Intro cutscenes for Death or Stage Clear.
 *
 * Pure Kotlin (no Android dependencies) so all transitions are unit-tested on JVM.
 */
class MasterFsm(
    private var config: SkpConfig
) {
    var currentState: GameState = GameState.TOWN
        private set

    var completedRuns: Int = 0
        private set

    private var currentMapIdx: Int = 0
    private var stateEnteredMs: Long = 0L
    private var lootStartedMs: Long = 0L
    private var bagStepIndex: Int = 0
    private var bagStepTsMs: Long = 0L
    private var cooldownUntilMs: Long = 0L
    private var runsSinceLastBagCheck: Int = 0
    private var lastEnemySeenMs: Long = 0L
    private var lastExploreProbeMs: Long = 0L
    private var hasSeenDungeonThisSession: Boolean = false
    private var pendingNewMapReset: Boolean = false

    fun updateConfig(newConfig: SkpConfig) {
        config = newConfig
    }

    fun reset(nowMs: Long = 0L) {
        currentState = GameState.TOWN
        stateEnteredMs = nowMs
        lootStartedMs = 0L
        bagStepIndex = 0
        cooldownUntilMs = 0L
        lastEnemySeenMs = 0L
        lastExploreProbeMs = 0L
        pendingNewMapReset = true
    }

    fun requestCooldownBreak(nowMs: Long, durationMs: Long) {
        cooldownUntilMs = maxOf(cooldownUntilMs, nowMs + durationMs)
        if (currentState == GameState.TOWN) {
            transitionTo(GameState.COOLDOWN_BREAK, nowMs)
        }
    }

    fun step(
        vision: VisionSnapshot,
        combatActionProvider: () -> CombatAction,
        thermalCooldownRequested: Boolean,
        humanizerBreakMs: Long
    ): BotCommand {
        val now = vision.timestampMs
        val hud = vision.hud
        val enemyNow = hasEnemies(vision)
        if (enemyNow) {
            lastEnemySeenMs = now
        }
        if (hud.inDungeon || vision.minimap.minimapVisible) {
            hasSeenDungeonThisSession = true
        }

        // 1. High-priority global overrides
        if (hud.isDarkLoading) {
            pendingNewMapReset = true
            transitionTo(GameState.LOADING, now)
            return BotCommand(GameState.LOADING, note = "Loading new map...")
        }

        // Death recovery ONLY outside Town (never falsely trigger in Chillstead!)
        if (hud.isDeathScreenLikely && !hud.inTown) {
            transitionTo(GameState.DEATH_RECOVERY, now)
            return BotCommand(
                state = GameState.DEATH_RECOVERY,
                tapTarget = config.controls.deathReturnTown,
                note = "Death detected -> Return to Town (No Gems)"
            )
        }

        // Boss intro cutscene / modal dialog inside dungeon: hold still safely without resetting run
        if (hud.inCutsceneOrMenu && !hud.inTown && !hud.inDungeon && hasSeenDungeonThisSession &&
            (currentState == GameState.DUNGEON_EXPLORE || currentState == GameState.DUNGEON_COMBAT)
        ) {
            return BotCommand(currentState, note = "Cutscene/Menu pause (holding)")
        }

        // Seamless start-anywhere: if user pressed RUN while already inside a dungeon, jump straight in!
        if ((currentState == GameState.TOWN || currentState == GameState.MAP_SELECT) &&
            hud.inDungeon && !hud.inTown
        ) {
            val triggerReset = pendingNewMapReset
            pendingNewMapReset = false
            val next = if (enemyNow) GameState.DUNGEON_COMBAT else GameState.DUNGEON_EXPLORE
            transitionTo(next, now)
            val cmd = if (next == GameState.DUNGEON_COMBAT) {
                handleCombat(vision, combatActionProvider)
            } else {
                handleExplore(vision)
            }
            return cmd.copy(newMapEntered = triggerReset)
        }

        // 2. If exiting LOADING, detect freshly rendered map and sync to dungeon or town
        if (currentState == GameState.LOADING) {
            val next = when {
                hud.inTown -> GameState.TOWN
                enemyNow -> GameState.DUNGEON_COMBAT
                hud.inDungeon || vision.minimap.minimapVisible -> GameState.DUNGEON_EXPLORE
                else -> GameState.TOWN
            }
            transitionTo(next, now)
            if (next == GameState.DUNGEON_EXPLORE || next == GameState.DUNGEON_COMBAT) {
                pendingNewMapReset = false
                val cmd = if (next == GameState.DUNGEON_COMBAT) {
                    handleCombat(vision, combatActionProvider)
                } else {
                    handleExplore(vision)
                }
                return cmd.copy(newMapEntered = true)
            }
        }

        // 3. State execution
        return when (currentState) {
            GameState.COOLDOWN_BREAK -> handleCooldownBreak(now, thermalCooldownRequested)
            GameState.TOWN -> handleTown(vision, thermalCooldownRequested, humanizerBreakMs)
            GameState.BAG_CLEANUP -> handleBagCleanup(now)
            GameState.MAP_SELECT -> handleMapSelect(now)
            GameState.DUNGEON_COMBAT -> handleCombat(vision, combatActionProvider)
            GameState.LOOT_PICKUP -> handleLootPickup(vision)
            GameState.DUNGEON_EXPLORE -> handleExplore(vision)
            GameState.STAGE_CLEAR -> handleStageClear(now)
            GameState.DEATH_RECOVERY -> {
                if (hud.inTown || hud.hpRatio > 0.5f) {
                    transitionTo(GameState.TOWN, now)
                }
                BotCommand(
                    GameState.DEATH_RECOVERY,
                    tapTarget = config.controls.deathReturnTown,
                    note = "Returning to town"
                )
            }
            else -> {
                transitionTo(GameState.TOWN, now)
                BotCommand(GameState.TOWN, note = "Fallback to town")
            }
        }
    }

    private fun hasEnemies(vision: VisionSnapshot): Boolean {
        return vision.enemy.detected ||
            vision.hud.bossBarRatio >= 0.025f ||
            vision.hud.enemyRedDensity >= ENEMY_COMBAT_THRESHOLD
    }

    private fun isCombatClear(vision: VisionSnapshot): Boolean {
        return !vision.enemy.detected &&
            vision.hud.bossBarRatio < 0.015f &&
            vision.hud.enemyRedDensity < ENEMY_CLEAR_THRESHOLD
    }

    private fun handleCooldownBreak(now: Long, thermalCooldownRequested: Boolean): BotCommand {
        if (!thermalCooldownRequested && now >= cooldownUntilMs) {
            transitionTo(GameState.TOWN, now)
            return BotCommand(GameState.TOWN, note = "Cooldown finished")
        }
        val remainSec = ((cooldownUntilMs - now).coerceAtLeast(0L)) / 1000L
        return BotCommand(GameState.COOLDOWN_BREAK, note = "Thermal/Human break (${remainSec}s)")
    }

    private fun handleTown(
        vision: VisionSnapshot,
        thermalCooldownRequested: Boolean,
        humanizerBreakMs: Long
    ): BotCommand {
        val now = vision.timestampMs

        if (thermalCooldownRequested) {
            cooldownUntilMs = maxOf(cooldownUntilMs, now + 300_000L)
            transitionTo(GameState.COOLDOWN_BREAK, now)
            return BotCommand(GameState.COOLDOWN_BREAK, note = "Thermal cooldown pause in town")
        }

        if (humanizerBreakMs > 0L) {
            cooldownUntilMs = now + humanizerBreakMs
            transitionTo(GameState.COOLDOWN_BREAK, now)
            return BotCommand(GameState.COOLDOWN_BREAK, note = "Scheduled humanizer break")
        }

        val needsBagClean = vision.hud.isBagFullLikely ||
            runsSinceLastBagCheck >= config.farmTarget.runsBeforeTownBagCheck
        if (needsBagClean) {
            bagStepIndex = 0
            bagStepTsMs = now
            transitionTo(GameState.BAG_CLEANUP, now)
            return BotCommand(GameState.BAG_CLEANUP, note = "Starting safe bulk bag cleanup")
        }

        // Enter map selection
        transitionTo(GameState.MAP_SELECT, now)
        return BotCommand(GameState.MAP_SELECT, note = "Opening map selection")
    }

    private fun handleBagCleanup(now: Long): BotCommand {
        if (now - bagStepTsMs < 1100L) {
            return BotCommand(GameState.BAG_CLEANUP, note = "Bag cleanup wait step=$bagStepIndex")
        }
        bagStepTsMs = now
        return when (bagStepIndex++) {
            0 -> BotCommand(
                GameState.BAG_CLEANUP,
                tapTarget = config.controls.bagBulkWhiteBlue,
                note = "Select bulk White/Green/Blue rarity"
            )
            1 -> BotCommand(
                GameState.BAG_CLEANUP,
                tapTarget = config.controls.bagDismantleConfirm,
                note = "Confirm bulk dismantle (Legendary/Insane untouched)"
            )
            else -> {
                runsSinceLastBagCheck = 0
                transitionTo(GameState.TOWN, now)
                BotCommand(GameState.TOWN, note = "Bag cleanup complete")
            }
        }
    }

    private fun handleMapSelect(now: Long): BotCommand {
        val elapsed = now - stateEnteredMs
        val maps = config.farmTarget.targetMaps
        val targetMap = maps.getOrNull(currentMapIdx % maps.size.coerceAtLeast(1))

        return when {
            elapsed < 900L && targetMap != null -> BotCommand(
                GameState.MAP_SELECT,
                tapTarget = ControlCircle(targetMap.mapPinX, targetMap.mapPinY, 0.04f),
                note = "Selecting map ${targetMap.name}"
            )
            elapsed < 2200L -> BotCommand(
                GameState.MAP_SELECT,
                tapTarget = config.controls.mapEnterButton,
                note = "Entering dungeon"
            )
            else -> {
                currentMapIdx++
                transitionTo(GameState.DUNGEON_EXPLORE, now)
                BotCommand(
                    GameState.DUNGEON_EXPLORE,
                    note = "Entered dungeon (learning new map)",
                    newMapEntered = true
                )
            }
        }
    }

    private fun handleCombat(
        vision: VisionSnapshot,
        combatActionProvider: () -> CombatAction
    ): BotCommand {
        val now = vision.timestampMs
        val sinceLastEnemy = now - lastEnemySeenMs
        if (isCombatClear(vision) && now - stateEnteredMs > 800L && sinceLastEnemy >= COMBAT_HYSTERESIS_MS) {
            return if (vision.bestLoot != null) {
                lootStartedMs = now
                transitionTo(GameState.LOOT_PICKUP, now)
                handleLootPickup(vision).copy(combatJustCleared = true)
            } else {
                transitionTo(GameState.DUNGEON_EXPLORE, now)
                handleExplore(vision).copy(combatJustCleared = true)
            }
        }

        val action = combatActionProvider()
        val enemyTag = when {
            vision.enemy.bossBarActive -> "BOSS"
            vision.enemy.enemyCount > 0 -> "Mobs:${vision.enemy.enemyCount}"
            vision.enemy.damageTriggered -> "Counter!"
            else -> "Engage"
        }
        return BotCommand(
            state = GameState.DUNGEON_COMBAT,
            joyDx = action.joyDx,
            joyDy = action.joyDy,
            policyButtons = action.buttonFlags,
            note = "Combat[$enemyTag] M#${vision.minimap.mapGenerationId} cls=${action.joyClass}"
        )
    }

    private fun handleLootPickup(vision: VisionSnapshot): BotCommand {
        val now = vision.timestampMs
        if (hasEnemies(vision)) {
            transitionTo(GameState.DUNGEON_COMBAT, now)
            return BotCommand(GameState.DUNGEON_COMBAT, note = "Enemies appeared during loot")
        }

        val loot = vision.bestLoot
        if (loot == null || now - lootStartedMs > config.farmTarget.lootPickupTimeoutMs) {
            transitionTo(GameState.DUNGEON_EXPLORE, now)
            return BotCommand(GameState.DUNGEON_EXPLORE, note = "Loot finished/timeout")
        }

        return BotCommand(
            state = GameState.LOOT_PICKUP,
            joyDx = if (loot.inInteractRange) 0f else loot.dirX,
            joyDy = if (loot.inInteractRange) 0f else loot.dirY,
            tapInteract = loot.inInteractRange,
            note = "Picking ${loot.priority.name} dist=${"%.2f".format(loot.distanceNorm)}"
        )
    }

    private fun handleExplore(vision: VisionSnapshot): BotCommand {
        val now = vision.timestampMs
        if (hasEnemies(vision)) {
            transitionTo(GameState.DUNGEON_COMBAT, now)
            return BotCommand(GameState.DUNGEON_COMBAT, note = "Enemy spotted -> Combat")
        }

        if (vision.bestLoot != null) {
            lootStartedMs = now
            transitionTo(GameState.LOOT_PICKUP, now)
            return handleLootPickup(vision)
        }

        if (vision.hud.inTown) {
            transitionTo(GameState.TOWN, now)
            return BotCommand(GameState.TOWN, note = "Back in Chillstead Town")
        }

        val nav = vision.minimap
        if (!nav.minimapVisible && !vision.hud.inDungeon && now - stateEnteredMs > 4500L) {
            completedRuns++
            runsSinceLastBagCheck++
            transitionTo(GameState.STAGE_CLEAR, now)
            return BotCommand(
                GameState.STAGE_CLEAR,
                tapTarget = config.controls.stageClearReturn,
                note = "Stage cleared -> Return to town"
            )
        }

        // Proactive skirmish probe while exploring new corridors:
        // In SKP, undamaged monsters often hide HP bars until first hit — pulsing Attack on Pointer 1
        // while Pointer 0 follows the minimap corridor immediately aggros & exposes mobs!
        val probeButtons = BooleanArray(7)
        if (nav.minimapVisible &&
            nav.targetType != NavTargetType.PORTAL &&
            now - lastExploreProbeMs >= EXPLORE_PROBE_ATTACK_MS
        ) {
            probeButtons[0] = true
            lastExploreProbeMs = now
        }

        return BotCommand(
            state = GameState.DUNGEON_EXPLORE,
            joyDx = nav.dirX,
            joyDy = nav.dirY,
            policyButtons = probeButtons,
            tapInteract = nav.targetType == NavTargetType.PORTAL,
            note = "Map#${nav.mapGenerationId} ${nav.targetType.name} C:${nav.exploredCells} F:${nav.frontierCount}"
        )
    }

    private fun handleStageClear(now: Long): BotCommand {
        if (now - stateEnteredMs > 2500L) {
            transitionTo(GameState.TOWN, now)
            return BotCommand(GameState.TOWN, note = "Back in town after run #$completedRuns")
        }
        return BotCommand(
            GameState.STAGE_CLEAR,
            tapTarget = config.controls.stageClearReturn,
            note = "Confirming stage clear"
        )
    }

    private fun transitionTo(next: GameState, nowMs: Long) {
        if (currentState != next) {
            currentState = next
            stateEnteredMs = nowMs
        }
    }

    companion object {
        const val ENEMY_COMBAT_THRESHOLD = 0.0025f
        const val ENEMY_CLEAR_THRESHOLD = 0.0008f
        const val COMBAT_HYSTERESIS_MS = 1400L
        const val EXPLORE_PROBE_ATTACK_MS = 550L
    }
}
