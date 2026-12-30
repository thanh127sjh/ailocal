package com.skpai.local.config

import android.content.Context
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File

@Serializable
data class InputDevicesConfig(
    val touchDevice: String = "/dev/input/event4",
    val volDownDevice: String = "/dev/input/event1",
    val volUpDevice: String = "/dev/input/event5",
    val rawMaxX: Int = 1079,
    val rawMaxY: Int = 2399
)

@Serializable
data class ControlCircle(
    val x: Float,
    val y: Float,
    val radius: Float
)

@Serializable
data class NormRect(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
) {
    fun contains(nx: Float, ny: Float): Boolean =
        nx in left..right && ny in top..bottom
}

@Serializable
data class ForbiddenRect(
    val name: String,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
) {
    fun contains(nx: Float, ny: Float): Boolean =
        nx in left..right && ny in top..bottom
}

@Serializable
data class HsvRange(
    val hMin: Int,
    val sMin: Int,
    val vMin: Int,
    val hMax: Int,
    val sMax: Int,
    val vMax: Int
)

@Serializable
data class ControlsConfig(
    val joystick: ControlCircle = ControlCircle(0.145f, 0.745f, 0.085f),
    val attack: ControlCircle = ControlCircle(0.875f, 0.775f, 0.055f),
    val skill1: ControlCircle = ControlCircle(0.765f, 0.840f, 0.038f),
    val skill2: ControlCircle = ControlCircle(0.780f, 0.675f, 0.038f),
    val skill3: ControlCircle = ControlCircle(0.855f, 0.565f, 0.038f),
    val skill4: ControlCircle = ControlCircle(0.935f, 0.595f, 0.038f),
    val dash: ControlCircle = ControlCircle(0.710f, 0.765f, 0.036f),
    val hpPotion: ControlCircle = ControlCircle(0.640f, 0.875f, 0.032f),
    val mpPotion: ControlCircle = ControlCircle(0.695f, 0.875f, 0.032f),
    val interact: ControlCircle = ControlCircle(0.875f, 0.775f, 0.055f),
    val swapPage: ControlCircle = ControlCircle(0.945f, 0.745f, 0.030f),
    val deathReturnTown: ControlCircle = ControlCircle(0.360f, 0.760f, 0.050f),
    val reconnectConfirm: ControlCircle = ControlCircle(0.500f, 0.640f, 0.050f),
    val stageClearReturn: ControlCircle = ControlCircle(0.500f, 0.820f, 0.055f),
    val mapEnterButton: ControlCircle = ControlCircle(0.810f, 0.845f, 0.055f),
    val bagBulkWhiteBlue: ControlCircle = ControlCircle(0.280f, 0.860f, 0.035f),
    val bagDismantleConfirm: ControlCircle = ControlCircle(0.800f, 0.860f, 0.045f)
) {
    /** Ordered 7 action buttons matching the Imitation Learning model Button Head. */
    fun policyButtons(): List<ControlCircle> =
        listOf(attack, skill1, skill2, skill3, skill4, dash, swapPage)
}

@Serializable
data class RoisConfig(
    val hpBar: NormRect = NormRect(0.070f, 0.048f, 0.225f, 0.072f),
    val mpBar: NormRect = NormRect(0.070f, 0.076f, 0.205f, 0.096f),
    val minimap: NormRect = NormRect(0.825f, 0.035f, 0.975f, 0.295f),
    val combatArea: NormRect = NormRect(0.080f, 0.120f, 0.920f, 0.860f),
    val lootArea: NormRect = NormRect(0.120f, 0.140f, 0.880f, 0.840f),
    val deathDialog: NormRect = NormRect(0.300f, 0.240f, 0.700f, 0.440f),
    val bagFullBadge: NormRect = NormRect(0.720f, 0.030f, 0.810f, 0.130f)
)

@Serializable
data class HsvRangesConfig(
    val hpRedLow: HsvRange = HsvRange(0, 120, 100, 12, 255, 255),
    val hpRedHigh: HsvRange = HsvRange(168, 120, 100, 179, 255, 255),
    val mpBlue: HsvRange = HsvRange(95, 110, 90, 130, 255, 255),
    val enemyBarRed: HsvRange = HsvRange(0, 160, 140, 8, 255, 255),
    val lootLegendaryOrange: HsvRange = HsvRange(12, 175, 180, 25, 255, 255),
    val lootInsaneRed: HsvRange = HsvRange(170, 185, 170, 179, 255, 255),
    val lootCardGold: HsvRange = HsvRange(24, 150, 195, 34, 255, 255),
    val lootChestCyan: HsvRange = HsvRange(84, 120, 170, 102, 255, 255),
    val minimapPlayer: HsvRange = HsvRange(50, 120, 180, 85, 255, 255),
    val minimapPortal: HsvRange = HsvRange(125, 120, 160, 155, 255, 255),
    val minimapBoss: HsvRange = HsvRange(0, 160, 160, 10, 255, 255)
)

@Serializable
data class TargetMapPin(
    val name: String,
    val mapPinX: Float,
    val mapPinY: Float
)

@Serializable
data class FarmTargetConfig(
    val targetMaps: List<TargetMapPin> = listOf(TargetMapPin("Map_1", 0.420f, 0.460f)),
    val dismantlePurple: Boolean = false,
    val runsBeforeTownBagCheck: Int = 4,
    val lootPickupTimeoutMs: Long = 4000L,
    val lootConfirmFrames: Int = 3
)

@Serializable
data class SafetyConfig(
    val hpPotionThreshold: Float = 0.45f,
    val mpPotionThreshold: Float = 0.25f,
    val potionCooldownMs: Long = 1400L,
    val stuckTimeMs: Long = 1500L,
    val stuckMovementThresholdPx: Float = 2.5f,
    val unstickDurationMs: Long = 650L
)

@Serializable
data class HumanizerConfig(
    val joystickEmaAlpha: Float = 0.35f,
    val tapJitterSigmaPx: Float = 6.0f,
    val tapJitterMaxPx: Float = 12.0f,
    val tapHoldMinMs: Long = 45L,
    val tapHoldMaxMs: Long = 95L,
    val microBreakMinRuns: Int = 3,
    val microBreakMaxRuns: Int = 5,
    val microBreakMinSec: Int = 20,
    val microBreakMaxSec: Int = 90,
    val longBreakEveryMin: Int = 50,
    val longBreakMinSec: Int = 300,
    val longBreakMaxSec: Int = 480
)

@Serializable
data class OvernightConfig(
    val targetFpsNormal: Int = 15,
    val targetFpsWarm: Int = 10,
    val warmTempC: Float = 39.0f,
    val cooldownPauseTempC: Float = 42.0f,
    val cooldownResumeTempC: Float = 37.5f,
    val emergencyStopTempC: Float = 45.0f,
    val minBatteryPctUnplugged: Int = 15,
    val dimBrightnessLevel: Int = 1,
    val freezeDetectSec: Int = 45,
    val freezeRestartSec: Int = 90,
    val maxRestartsPer15Min: Int = 3
)

@Serializable
data class SkpConfig(
    val schemaVersion: Int = 1,
    val deviceProfile: String = "Redmi_K30_Pro_Zoom_SM8250_Android12",
    val targetPackage: String = "com.chillyroom.skp.vn",
    val targetLauncher: String = "com.chillyroom.skp.vn/com.chillyroomsdk.sdkbridge.privacy.BasePrivacyActivity",
    val externalBaseDir: String = "/storage/emulated/0/Documents/SKP_AI",
    val modelFileName: String = "combat_policy.tflite",
    val captureWidth: Int = 480,
    val captureHeight: Int = 216,
    val modelInputWidth: Int = 224,
    val modelInputHeight: Int = 128,
    val frameStackSize: Int = 4,
    val inputDevices: InputDevicesConfig = InputDevicesConfig(),
    val controls: ControlsConfig = ControlsConfig(),
    val forbiddenRects: List<ForbiddenRect> = listOf(
        ForbiddenRect("gem_revive_button_guard", 0.530f, 0.670f, 0.760f, 0.840f)
    ),
    val rois: RoisConfig = RoisConfig(),
    val hsvRanges: HsvRangesConfig = HsvRangesConfig(),
    val farmTarget: FarmTargetConfig = FarmTargetConfig(),
    val safety: SafetyConfig = SafetyConfig(),
    val humanizer: HumanizerConfig = HumanizerConfig(),
    val overnight: OvernightConfig = OvernightConfig()
) {
    fun isForbiddenTap(normX: Float, normY: Float): Boolean =
        forbiddenRects.any { it.contains(normX, normY) }

    fun modelFile(): File = File(File(externalBaseDir, "models"), modelFileName)
    fun datasetsDir(): File = File(externalBaseDir, "datasets")
    fun logsDir(): File = File(externalBaseDir, "logs")
    fun configFile(): File = File(File(externalBaseDir, "configs"), "layout_config.json")
}

object SkpConfigRepository {
    private val json = Json {
        prettyPrint = true
        ignoreUnknownKeys = true
        encodeDefaults = true
    }

    fun ensureDirectories(baseDir: String): File {
        val root = File(baseDir)
        listOf("models", "configs", "datasets", "logs").forEach {
            File(root, it).mkdirs()
        }
        return root
    }

    fun loadOrCreate(context: Context): SkpConfig {
        val defaults = SkpConfig()
        return try {
            ensureDirectories(defaults.externalBaseDir)
            val cfgFile = defaults.configFile()
            if (!cfgFile.exists()) {
                val assetText = runCatching {
                    context.assets.open("redmi_k30pro_default.json").bufferedReader().use { it.readText() }
                }.getOrNull()
                if (assetText != null) {
                    cfgFile.writeText(assetText)
                } else {
                    cfgFile.writeText(json.encodeToString(defaults))
                }
            }
            json.decodeFromString<SkpConfig>(cfgFile.readText())
        } catch (_: Throwable) {
            defaults
        }
    }

    fun save(config: SkpConfig): Boolean = runCatching {
        ensureDirectories(config.externalBaseDir)
        config.configFile().writeText(json.encodeToString(config))
        true
    }.getOrDefault(false)

    fun parseJson(raw: String): SkpConfig = json.decodeFromString(raw)
}
