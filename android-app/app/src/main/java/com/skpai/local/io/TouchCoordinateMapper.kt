package com.skpai.local.io

import com.skpai.local.config.ControlsConfig
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.roundToInt
import kotlin.math.sin

data class NormPoint(val x: Float, val y: Float)

data class EncodedTouchAction(
    val joyDx: Float,
    val joyDy: Float,
    val joyClass: Int,
    val buttons: IntArray
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is EncodedTouchAction) return false
        return joyDx == other.joyDx && joyDy == other.joyDy && joyClass == other.joyClass && buttons.contentEquals(other.buttons)
    }

    override fun hashCode(): Int {
        var r = joyDx.hashCode()
        r = 31 * r + joyDy.hashCode()
        r = 31 * r + joyClass
        r = 31 * r + buttons.contentHashCode()
        return r
    }
}

/**
 * Pure-Kotlin coordinate transform & 17-class joystick quantization for Redmi K30 Pro fts_ts.
 * Surface rotation constants match android.view.Surface: ROTATION_0=0, ROTATION_90=1, ROTATION_180=2, ROTATION_270=3.
 */
object TouchCoordinateMapper {
    const val NUM_JOY_DIRECTIONS = 16
    const val NUM_JOY_CLASSES = 17 // 0 = IDLE, 1..16 = 22.5-degree sectors
    const val NUM_POLICY_BUTTONS = 7
    const val JOY_DEADZONE = 0.18f

    fun rawToNormalized(
        rawX: Int,
        rawY: Int,
        rawMaxX: Int,
        rawMaxY: Int,
        surfaceRotation: Int
    ): NormPoint {
        val fx = (rawX.toFloat() / rawMaxX.coerceAtLeast(1)).coerceIn(0f, 1f)
        val fy = (rawY.toFloat() / rawMaxY.coerceAtLeast(1)).coerceIn(0f, 1f)
        return when (surfaceRotation) {
            1 -> NormPoint(x = fy, y = 1f - fx)        // ROTATION_90 (standard landscape)
            3 -> NormPoint(x = 1f - fy, y = fx)        // ROTATION_270 (reverse landscape)
            2 -> NormPoint(x = 1f - fx, y = 1f - fy)   // ROTATION_180
            else -> NormPoint(x = fx, y = fy)          // ROTATION_0
        }
    }

    fun vectorToJoyClass(dx: Float, dy: Float, deadzone: Float = JOY_DEADZONE): Int {
        val mag = hypot(dx.toDouble(), dy.toDouble()).toFloat()
        if (mag < deadzone) return 0
        var angleDeg = Math.toDegrees(atan2(dy.toDouble(), dx.toDouble()))
        if (angleDeg < 0.0) angleDeg += 360.0
        val sector = ((angleDeg + 11.25) / 22.5).toInt() % NUM_JOY_DIRECTIONS
        return sector + 1
    }

    fun joyClassToVector(joyClass: Int): Pair<Float, Float> {
        if (joyClass <= 0 || joyClass > NUM_JOY_DIRECTIONS) return 0f to 0f
        val rad = (joyClass - 1) * (2.0 * PI / NUM_JOY_DIRECTIONS)
        return cos(rad).toFloat() to sin(rad).toFloat()
    }

    fun encodeActiveFingers(
        activeFingers: Collection<NormPoint>,
        controls: ControlsConfig,
        floatingJoyAnchor: NormPoint? = null
    ): EncodedTouchAction {
        var joyDx = 0f
        var joyDy = 0f
        var joyActive = false
        val buttons = IntArray(NUM_POLICY_BUTTONS)
        val policyBtns = controls.policyButtons()

        val anchorX = floatingJoyAnchor?.x ?: controls.joystick.x
        val anchorY = floatingJoyAnchor?.y ?: controls.joystick.y

        for (pt in activeFingers) {
            // Left half controls floating virtual joystick anchored at touch-down point
            val jdx = pt.x - anchorX
            val jdy = pt.y - anchorY
            val jDist = hypot(jdx.toDouble(), jdy.toDouble()).toFloat()
            if (pt.x < 0.45f && jDist <= controls.joystick.radius * 3.0f) {
                val scale = (controls.joystick.radius * 0.75f).coerceAtLeast(0.01f)
                val nx = jdx / scale
                val ny = jdy / scale
                val mag = hypot(nx.toDouble(), ny.toDouble()).toFloat()
                if (mag > 1f) {
                    joyDx = nx / mag
                    joyDy = ny / mag
                } else {
                    joyDx = nx
                    joyDy = ny
                }
                joyActive = true
                continue
            }

            // Right half controls skill/attack/dash/swap buttons
            for (i in policyBtns.indices) {
                val btn = policyBtns[i]
                val dist = hypot((pt.x - btn.x).toDouble(), (pt.y - btn.y).toDouble()).toFloat()
                if (dist <= btn.radius * 1.35f) {
                    buttons[i] = 1
                }
            }
        }

        val finalDx = if (joyActive) joyDx else 0f
        val finalDy = if (joyActive) joyDy else 0f
        return EncodedTouchAction(
            joyDx = finalDx,
            joyDy = finalDy,
            joyClass = vectorToJoyClass(finalDx, finalDy),
            buttons = buttons
        )
    }

    fun normToScreenPx(normX: Float, normY: Float, screenWidth: Int, screenHeight: Int): Pair<Float, Float> {
        val px = (normX.coerceIn(0f, 1f) * (screenWidth - 1)).roundToInt().toFloat()
        val py = (normY.coerceIn(0f, 1f) * (screenHeight - 1)).roundToInt().toFloat()
        return px to py
    }
}
