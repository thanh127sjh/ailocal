package com.skpai.local.brain

import com.skpai.local.io.TouchCoordinateMapper
import com.skpai.local.vision.VisionSnapshot
import kotlin.math.hypot

/**
 * Hybrid Combat Tactics Engine fusing:
 *  1) LiteRT GPU Imitation Learning policy (human dodge, kiting & build intuition),
 *  2) Real-time Enemy localization (gap-close toward detected monster / orbit-strafe / low-HP kite),
 *  3) Cooldown-aware Skill 1..4 + Attack + Dash rotation so the hero actively kills monsters
 *     even when sparse training data causes low raw neural button probabilities.
 *
 * Pure Kotlin (unit-tested on JVM).
 */
class CombatTacticsEngine {
    private var nextSkillSlot = 0 // Cycles 0..3 -> button indices 1..4 (skill1..skill4)
    private var lastSkillCastMs = 0L
    private var lastAttackMs = 0L
    private var lastDashMs = 0L
    private var strafeSign = 1f
    private var lastStrafeFlipMs = 0L
    private var lastKnownEnemyDx = 0f
    private var lastKnownEnemyDy = 0f
    private var lastKnownEnemyMs = 0L

    fun reset() {
        nextSkillSlot = 0
        lastSkillCastMs = 0L
        lastAttackMs = 0L
        lastDashMs = 0L
        lastKnownEnemyDx = 0f
        lastKnownEnemyDy = 0f
        lastKnownEnemyMs = 0L
    }

    fun decide(
        neural: CombatAction,
        vision: VisionSnapshot,
        nowMs: Long
    ): CombatAction {
        val enemy = vision.enemy
        val hud = vision.hud
        val nav = vision.minimap

        if (enemy.hasLocalizedTarget) {
            lastKnownEnemyDx = enemy.dirX
            lastKnownEnemyDy = enemy.dirY
            lastKnownEnemyMs = nowMs
        }

        if (nowMs - lastStrafeFlipMs >= 2400L) {
            strafeSign = -strafeSign
            lastStrafeFlipMs = nowMs
        }

        // 1. Movement Fusion: neural dodge/kiting + reactive enemy targeting
        val neuralMag = hypot(neural.joyDx.toDouble(), neural.joyDy.toDouble()).toFloat()
        var moveDx = neural.joyDx
        var moveDy = neural.joyDy

        when {
            enemy.hasLocalizedTarget && enemy.distNorm > 0.25f -> {
                // Far monster: gap-close aggressively while preserving 30% neural dodge/positioning
                moveDx = enemy.dirX * 0.72f + neural.joyDx * 0.28f
                moveDy = enemy.dirY * 0.72f + neural.joyDy * 0.28f
            }
            enemy.hasLocalizedTarget && hud.hpRatio < 0.38f -> {
                // Low HP: kite away + strafe perpendicular
                val perpX = -enemy.dirY * strafeSign
                val perpY = enemy.dirX * strafeSign
                moveDx = -enemy.dirX * 0.45f + perpX * 0.35f + neural.joyDx * 0.20f
                moveDy = -enemy.dirY * 0.45f + perpY * 0.35f + neural.joyDy * 0.20f
            }
            enemy.hasLocalizedTarget -> {
                // Optimal combat range (0.08..0.25): blend LiteRT policy with gentle orbit strafe
                val perpX = -enemy.dirY * strafeSign
                val perpY = enemy.dirX * strafeSign
                if (neuralMag >= 0.25f) {
                    moveDx = neural.joyDx * 0.62f + perpX * 0.28f + enemy.dirX * 0.10f
                    moveDy = neural.joyDy * 0.62f + perpY * 0.28f + enemy.dirY * 0.10f
                } else {
                    // Never freeze idle next to monsters if neural predicted class 0
                    moveDx = perpX * 0.70f + enemy.dirX * 0.30f
                    moveDy = perpY * 0.70f + enemy.dirY * 0.30f
                }
            }
            nowMs - lastKnownEnemyMs <= 1600L && neuralMag < 0.25f -> {
                // Enemy briefly occluded by bright AoE VFX: stay engaged toward last known target
                moveDx = lastKnownEnemyDx * 0.65f + nav.dirX * 0.35f
                moveDy = lastKnownEnemyDy * 0.65f + nav.dirY * 0.35f
            }
            neuralMag < 0.25f && nav.minimapVisible -> {
                // Boss or damage-triggered fight without localized bar: gently follow minimap walkable dir
                moveDx = nav.dirX * 0.65f
                moveDy = nav.dirY * 0.65f
            }
        }

        val outMag = hypot(moveDx.toDouble(), moveDy.toDouble()).toFloat()
        if (outMag > 1e-3f) {
            val scale = outMag.coerceAtLeast(0.75f).coerceAtMost(1f) / outMag
            moveDx *= scale
            moveDy *= scale
        }

        // 2. Smart Button Selection: Dash > Cooldown-Ready Skills (S1..S4) > Attack
        val flags = BooleanArray(TouchCoordinateMapper.NUM_POLICY_BUTTONS)
        val probs = neural.buttonProbs

        // A) Dash (index 5): neural suggestion OR urgent dodge OR long gap-close
        val dashReady = hud.skillReady.getOrElse(4) { 1f } >= 0.5f
        val wantDash = dashReady && (nowMs - lastDashMs >= DASH_COOLDOWN_MS) && (
            probs.getOrElse(5) { 0f } >= 0.32f ||
                neural.buttonFlags.getOrElse(5) { false } ||
                enemy.damageTriggered ||
                (enemy.hasLocalizedTarget && enemy.distNorm > 0.33f)
            )
        if (wantDash) {
            flags[5] = true
            lastDashMs = nowMs
        }

        // B) Skills S1..S4 (button indices 1..4, skillReady indices 0..3)
        var firedSkill = false
        if (!wantDash && hud.mpRatio >= MIN_SKILL_MP_RATIO && (nowMs - lastSkillCastMs >= SKILL_CAST_INTERVAL_MS)) {
            // First honor highest-probability ready skill predicted by neural model
            var bestNeuralSkill = -1
            var bestNeuralProb = 0.28f
            for (s in 0 until 4) {
                val p = probs.getOrElse(s + 1) { 0f }
                val ready = hud.skillReady.getOrElse(s) { 1f } >= 0.5f
                if (ready && p >= bestNeuralProb) {
                    bestNeuralProb = p
                    bestNeuralSkill = s
                }
            }

            val chosenSkill = if (bestNeuralSkill != -1) {
                bestNeuralSkill
            } else {
                // Round-robin rotation across ready skills so hero reliably unleashes its build
                var pick = -1
                for (offset in 0 until 4) {
                    val idx = (nextSkillSlot + offset) % 4
                    if (hud.skillReady.getOrElse(idx) { 1f } >= 0.5f) {
                        pick = idx
                        break
                    }
                }
                pick
            }

            if (chosenSkill in 0..3) {
                flags[chosenSkill + 1] = true
                nextSkillSlot = (chosenSkill + 1) % 4
                lastSkillCastMs = nowMs
                firedSkill = true
            }
        }

        // C) Primary Attack (index 0): continuous cadence between skills & dashes
        if (!wantDash && !firedSkill && (nowMs - lastAttackMs >= ATTACK_INTERVAL_MS)) {
            flags[0] = true
            lastAttackMs = nowMs
        }

        val joyCls = TouchCoordinateMapper.vectorToJoyClass(moveDx, moveDy)
        return CombatAction(
            joyDx = moveDx,
            joyDy = moveDy,
            joyClass = joyCls,
            joyConfidence = neural.joyConfidence,
            buttonFlags = flags,
            buttonProbs = probs
        )
    }

    companion object {
        private const val SKILL_CAST_INTERVAL_MS = 520L
        private const val ATTACK_INTERVAL_MS = 180L
        private const val DASH_COOLDOWN_MS = 1400L
        private const val MIN_SKILL_MP_RATIO = 0.14f
    }
}
