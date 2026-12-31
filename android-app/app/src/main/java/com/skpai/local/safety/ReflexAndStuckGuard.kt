package com.skpai.local.safety

import com.skpai.local.brain.BotCommand
import com.skpai.local.config.SkpConfig
import com.skpai.local.vision.GameState
import com.skpai.local.vision.VisionSnapshot
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

data class GuardedOutput(
    val command: BotCommand,
    val triggerHpPotion: Boolean = false,
    val triggerMpPotion: Boolean = false,
    val unstickActive: Boolean = false,
    val newlyStuckDetected: Boolean = false
)

/**
 * Deterministic top-priority reflex & wall-stuck recovery layer.
 * Guarantees HP/MP potions never depend on rare-class neural predictions and breaks wall traps automatically.
 */
class ReflexAndStuckGuard(
    private var config: SkpConfig
) {
    private var lastHpPotionMs = 0L
    private var lastMpPotionMs = 0L
    private var stuckSinceMs = 0L
    private var unstickUntilMs = 0L
    private var unstickSign = 1f

    fun updateConfig(newConfig: SkpConfig) {
        config = newConfig
    }

    fun reset() {
        stuckSinceMs = 0L
        unstickUntilMs = 0L
    }

    fun apply(command: BotCommand, vision: VisionSnapshot): GuardedOutput {
        val now = vision.timestampMs
        val inDungeon = command.state == GameState.DUNGEON_COMBAT ||
            command.state == GameState.DUNGEON_EXPLORE ||
            command.state == GameState.LOOT_PICKUP

        var hpPot = false
        var mpPot = false
        if (inDungeon && !vision.hud.isDarkLoading && !vision.hud.isDeathScreenLikely) {
            if (vision.hud.hpRatio in 0.03f..config.safety.hpPotionThreshold &&
                now - lastHpPotionMs >= config.safety.potionCooldownMs
            ) {
                hpPot = true
                lastHpPotionMs = now
            }
            if (vision.hud.mpRatio in 0.01f..config.safety.mpPotionThreshold &&
                now - lastMpPotionMs >= config.safety.potionCooldownMs
            ) {
                mpPot = true
                lastMpPotionMs = now
            }
        }

        // Wall-stuck detection when pushing joystick inside dungeon
        val joyMag = hypot(command.joyDx.toDouble(), command.joyDy.toDouble()).toFloat()
        var outCmd = command
        var unstickActive = false
        var newlyStuck = false

        if (inDungeon && joyMag >= 0.30f && vision.minimap.minimapVisible) {
            if (now < unstickUntilMs) {
                outCmd = buildUnstickCommand(command)
                unstickActive = true
            } else if (vision.minimap.movementDeltaPx < config.safety.stuckMovementThresholdPx) {
                if (stuckSinceMs == 0L) {
                    stuckSinceMs = now
                } else if (now - stuckSinceMs >= config.safety.stuckTimeMs) {
                    unstickUntilMs = now + config.safety.unstickDurationMs
                    unstickSign = -unstickSign
                    stuckSinceMs = 0L
                    outCmd = buildUnstickCommand(command)
                    unstickActive = true
                    newlyStuck = true
                }
            } else {
                stuckSinceMs = 0L
            }
        } else {
            stuckSinceMs = 0L
        }

        return GuardedOutput(
            command = outCmd,
            triggerHpPotion = hpPot,
            triggerMpPotion = mpPot,
            unstickActive = unstickActive,
            newlyStuckDetected = newlyStuck
        )
    }

    private fun buildUnstickCommand(original: BotCommand): BotCommand {
        // Rotate movement vector by +/- 105 degrees and trigger Dash (button index 5)
        val angleRad = Math.toRadians(105.0 * unstickSign)
        val c = cos(angleRad).toFloat()
        val s = sin(angleRad).toFloat()
        val rx = (original.joyDx * c - original.joyDy * s).coerceIn(-1f, 1f)
        val ry = (original.joyDx * s + original.joyDy * c).coerceIn(-1f, 1f)
        val btns = original.policyButtons.copyOf()
        if (btns.size > 5) btns[5] = true
        return original.copy(
            joyDx = rx,
            joyDy = ry,
            policyButtons = btns,
            note = "UNSTICK maneuver"
        )
    }
}
