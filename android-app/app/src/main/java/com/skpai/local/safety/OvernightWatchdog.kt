package com.skpai.local.safety

import com.skpai.local.config.SkpConfig

data class DeviceTelemetry(
    val batteryTempC: Float,
    val batteryPct: Int,
    val isCharging: Boolean
)

enum class WatchdogAction {
    NORMAL,
    REDUCE_FPS_WARM,
    PAUSE_THERMAL_COOLDOWN,
    TAP_RECONNECT_FREEZE,
    RESTART_GAME,
    EMERGENCY_STOP
}

data class WatchdogDecision(
    val action: WatchdogAction,
    val targetFps: Int,
    val reason: String
)

/**
 * Overnight reliability supervisor for Redmi K30 Pro (SM8250 / AMOLED):
 * - Dynamic FPS thermal throttling & town cooldown pauses
 * - Battery safety cutoff when unplugged
 * - Frozen-screen dHash detection & foreground crash relaunch capped at 3 restarts / 15 min
 */
class OvernightWatchdog(
    private var config: SkpConfig
) {
    private var inThermalCooldown = false
    private var lastDHash: Long = 0L
    private var hashUnchangedSinceMs: Long = 0L
    private val restartTimestampsMs = ArrayDeque<Long>()

    fun updateConfig(newConfig: SkpConfig) {
        config = newConfig
    }

    fun reset(nowMs: Long = 0L) {
        inThermalCooldown = false
        lastDHash = 0L
        hashUnchangedSinceMs = nowMs
        restartTimestampsMs.clear()
    }

    fun evaluate(
        telemetry: DeviceTelemetry,
        currentDHash: Long,
        foregroundPackage: String,
        isInPlannedBreak: Boolean,
        nowMs: Long
    ): WatchdogDecision {
        val ov = config.overnight

        // 1. Hard hardware protection (temperature / battery)
        if (telemetry.batteryTempC >= ov.emergencyStopTempC) {
            return WatchdogDecision(
                WatchdogAction.EMERGENCY_STOP,
                0,
                "Overheat cutoff: ${"%.1f".format(telemetry.batteryTempC)}C >= ${ov.emergencyStopTempC}C"
            )
        }
        if (!telemetry.isCharging && telemetry.batteryPct <= ov.minBatteryPctUnplugged) {
            return WatchdogDecision(
                WatchdogAction.EMERGENCY_STOP,
                0,
                "Low battery unplugged: ${telemetry.batteryPct}%"
            )
        }

        // 2. Hysteresis thermal cooldown in town
        if (telemetry.batteryTempC >= ov.cooldownPauseTempC) {
            inThermalCooldown = true
        } else if (inThermalCooldown && telemetry.batteryTempC <= ov.cooldownResumeTempC) {
            inThermalCooldown = false
        }
        if (inThermalCooldown) {
            return WatchdogDecision(
                WatchdogAction.PAUSE_THERMAL_COOLDOWN,
                ov.targetFpsWarm,
                "Cooling down (${"%.1f".format(telemetry.batteryTempC)}C -> <=${ov.cooldownResumeTempC}C)"
            )
        }

        // 3. Foreground game crash check (skip if foreground unknown)
        if (foregroundPackage.isNotBlank() && foregroundPackage != config.targetPackage) {
            return requestRestartOrStop(nowMs, "Game left foreground ($foregroundPackage)")
        }

        // 4. Frozen frame perceptual-hash check (skip during intentional cooldown break)
        if (!isInPlannedBreak) {
            val hamming = java.lang.Long.bitCount(currentDHash xor lastDHash)
            if (lastDHash == 0L || hamming > 3) {
                lastDHash = currentDHash
                hashUnchangedSinceMs = nowMs
            } else {
                val frozenSec = (nowMs - hashUnchangedSinceMs) / 1000L
                if (frozenSec >= ov.freezeRestartSec) {
                    hashUnchangedSinceMs = nowMs
                    return requestRestartOrStop(nowMs, "Screen frozen ${frozenSec}s")
                }
                if (frozenSec >= ov.freezeDetectSec) {
                    return WatchdogDecision(
                        WatchdogAction.TAP_RECONNECT_FREEZE,
                        ov.targetFpsWarm,
                        "Screen static ${frozenSec}s -> probing reconnect"
                    )
                }
            }
        } else {
            hashUnchangedSinceMs = nowMs
        }

        // 5. Dynamic FPS selection
        return if (telemetry.batteryTempC >= ov.warmTempC) {
            WatchdogDecision(
                WatchdogAction.REDUCE_FPS_WARM,
                ov.targetFpsWarm,
                "Warm (${"%.1f".format(telemetry.batteryTempC)}C) -> ${ov.targetFpsWarm} FPS"
            )
        } else {
            WatchdogDecision(
                WatchdogAction.NORMAL,
                ov.targetFpsNormal,
                "OK (${"%.1f".format(telemetry.batteryTempC)}C, ${telemetry.batteryPct}%)"
            )
        }
    }

    private fun requestRestartOrStop(nowMs: Long, reason: String): WatchdogDecision {
        val windowMs = 15 * 60_000L
        while (restartTimestampsMs.isNotEmpty() && nowMs - restartTimestampsMs.first() > windowMs) {
            restartTimestampsMs.removeFirst()
        }
        if (restartTimestampsMs.size >= config.overnight.maxRestartsPer15Min) {
            return WatchdogDecision(
                WatchdogAction.EMERGENCY_STOP,
                0,
                "Too many restarts (${restartTimestampsMs.size} in 15m; server maintenance?): $reason"
            )
        }
        restartTimestampsMs.addLast(nowMs)
        return WatchdogDecision(WatchdogAction.RESTART_GAME, config.overnight.targetFpsWarm, reason)
    }
}
