package com.skpai.local.vision

enum class GameState {
    UNKNOWN,
    LOADING,
    TOWN,
    MAP_SELECT,
    DUNGEON_EXPLORE,
    DUNGEON_COMBAT,
    LOOT_PICKUP,
    STAGE_CLEAR,
    DEATH_RECOVERY,
    BAG_CLEANUP,
    COOLDOWN_BREAK,
    DISCONNECT_POPUP
}

data class HudMetrics(
    val hpRatio: Float = 1f,
    val mpRatio: Float = 1f,
    val skillReady: FloatArray = floatArrayOf(1f, 1f, 1f, 1f, 1f), // s1..s4, dash
    val enemyRedDensity: Float = 0f,
    val isDarkLoading: Boolean = false,
    val isDeathScreenLikely: Boolean = false,
    val isBagFullLikely: Boolean = false
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is HudMetrics) return false
        return hpRatio == other.hpRatio &&
            mpRatio == other.mpRatio &&
            skillReady.contentEquals(other.skillReady) &&
            enemyRedDensity == other.enemyRedDensity &&
            isDarkLoading == other.isDarkLoading &&
            isDeathScreenLikely == other.isDeathScreenLikely &&
            isBagFullLikely == other.isBagFullLikely
    }

    override fun hashCode(): Int {
        var r = hpRatio.hashCode()
        r = 31 * r + mpRatio.hashCode()
        r = 31 * r + skillReady.contentHashCode()
        r = 31 * r + enemyRedDensity.hashCode()
        r = 31 * r + isDarkLoading.hashCode()
        r = 31 * r + isDeathScreenLikely.hashCode()
        r = 31 * r + isBagFullLikely.hashCode()
        return r
    }
}

enum class NavTargetType {
    NONE,
    FRONTIER,
    PORTAL,
    BOSS
}

data class MinimapGuidance(
    val dirX: Float = 0f,
    val dirY: Float = 0f,
    val targetType: NavTargetType = NavTargetType.NONE,
    val playerPosX: Float = 0.5f,
    val playerPosY: Float = 0.5f,
    val movementDeltaPx: Float = 0f,
    val minimapVisible: Boolean = false
)

enum class LootPriority(val rank: Int) {
    INSANE_RED(4),
    CARD_GOLD(3),
    LEGENDARY_ORANGE(2),
    CHEST_CYAN(1)
}

data class LootTarget(
    val priority: LootPriority,
    val normX: Float,
    val normY: Float,
    val dirX: Float,
    val dirY: Float,
    val distanceNorm: Float,
    val inInteractRange: Boolean,
    val confirmedFrames: Int
)

data class VisionSnapshot(
    val timestampMs: Long,
    val hud: HudMetrics,
    val minimap: MinimapGuidance,
    val bestLoot: LootTarget?
)
