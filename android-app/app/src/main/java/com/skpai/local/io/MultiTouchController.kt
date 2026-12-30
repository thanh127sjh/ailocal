package com.skpai.local.io

import com.skpai.local.config.SkpConfig
import kotlin.math.hypot

/** Low-level touch injection bridge implemented by Shizuku UserService (and mocked in unit tests). */
interface TouchInjectionBridge {
    fun injectMultiTouch(
        pointerIds: IntArray,
        xs: FloatArray,
        ys: FloatArray,
        action: Int,
        downTime: Long
    ): Boolean

    fun releaseAllPointers()
    fun uptimeMs(): Long
}

/**
 * True multi-touch state machine:
 * - Pointer 0 is reserved exclusively for continuous left virtual joystick dragging.
 * - Pointer 1..N are used for concurrent right-hand taps/holds without releasing Pointer 0.
 * - Hard-blocks any coordinate landing inside SkpConfig.forbiddenRects (e.g., Gem Revive button).
 */
class MultiTouchController(
    private val bridge: TouchInjectionBridge,
    private var config: SkpConfig,
    private var screenWidth: Int = 2400,
    private var screenHeight: Int = 1080
) {
    companion object {
        const val POINTER_JOYSTICK = 0
        const val POINTER_BUTTON_BASE = 1

        // Mirror android.view.MotionEvent constants so this class stays unit-testable on JVM
        const val ACTION_DOWN = 0
        const val ACTION_UP = 1
        const val ACTION_MOVE = 2
        const val ACTION_POINTER_DOWN = 5
        const val ACTION_POINTER_UP = 6
        const val ACTION_POINTER_INDEX_SHIFT = 8
    }

    private data class ActivePointer(var x: Float, var y: Float)

    private val activePointers = LinkedHashMap<Int, ActivePointer>()
    private var currentDownTime: Long = 0L

    @Synchronized
    fun updateConfig(newConfig: SkpConfig, width: Int = screenWidth, height: Int = screenHeight) {
        config = newConfig
        screenWidth = width
        screenHeight = height
    }

    @Synchronized
    fun activePointerCount(): Int = activePointers.size

    @Synchronized
    fun hasPointer(pointerId: Int): Boolean = activePointers.containsKey(pointerId)

    /**
     * Continuously holds/drags the left joystick. Passing (0, 0) releases Pointer 0 cleanly.
     */
    @Synchronized
    fun setJoystickVector(dx: Float, dy: Float): Boolean {
        val mag = hypot(dx.toDouble(), dy.toDouble()).toFloat()
        if (mag < 0.05f) {
            return if (activePointers.containsKey(POINTER_JOYSTICK)) {
                pointerUp(POINTER_JOYSTICK)
            } else {
                true
            }
        }

        val clampedMag = mag.coerceAtMost(1f)
        val nx = dx / mag * clampedMag
        val ny = dy / mag * clampedMag

        val joy = config.controls.joystick
        val targetNormX = (joy.x + nx * joy.radius).coerceIn(0.01f, 0.99f)
        val targetNormY = (joy.y + ny * joy.radius).coerceIn(0.01f, 0.99f)

        val (px, py) = TouchCoordinateMapper.normToScreenPx(targetNormX, targetNormY, screenWidth, screenHeight)
        return if (!activePointers.containsKey(POINTER_JOYSTICK)) {
            // Start at joystick center first so Unity's dynamic joystick anchors reliably
            val (cx, cy) = TouchCoordinateMapper.normToScreenPx(joy.x, joy.y, screenWidth, screenHeight)
            pointerDown(POINTER_JOYSTICK, cx, cy, joy.x, joy.y) &&
                pointerMove(POINTER_JOYSTICK, px, py, targetNormX, targetNormY)
        } else {
            pointerMove(POINTER_JOYSTICK, px, py, targetNormX, targetNormY)
        }
    }

    /**
     * Presses a button pointer concurrently without disturbing Pointer 0 (joystick).
     * Returns false and blocks injection if the target falls inside any forbidden rectangle.
     */
    @Synchronized
    fun buttonDown(slotOffset: Int, normX: Float, normY: Float, jitterPxX: Float = 0f, jitterPxY: Float = 0f): Boolean {
        if (config.isForbiddenTap(normX, normY)) {
            return false
        }
        val pointerId = POINTER_BUTTON_BASE + slotOffset.coerceIn(0, 4)
        val (baseX, baseY) = TouchCoordinateMapper.normToScreenPx(normX, normY, screenWidth, screenHeight)
        val finalX = (baseX + jitterPxX).coerceIn(0f, (screenWidth - 1).toFloat())
        val finalY = (baseY + jitterPxY).coerceIn(0f, (screenHeight - 1).toFloat())
        val finalNormX = finalX / (screenWidth - 1).coerceAtLeast(1)
        val finalNormY = finalY / (screenHeight - 1).coerceAtLeast(1)
        if (config.isForbiddenTap(finalNormX, finalNormY)) {
            return false
        }
        return if (activePointers.containsKey(pointerId)) {
            pointerMove(pointerId, finalX, finalY, finalNormX, finalNormY)
        } else {
            pointerDown(pointerId, finalX, finalY, finalNormX, finalNormY)
        }
    }

    @Synchronized
    fun buttonUp(slotOffset: Int): Boolean {
        val pointerId = POINTER_BUTTON_BASE + slotOffset.coerceIn(0, 4)
        return if (activePointers.containsKey(pointerId)) {
            pointerUp(pointerId)
        } else {
            true
        }
    }

    @Synchronized
    fun releaseAll() {
        val ids = activePointers.keys.toList().reversed()
        for (id in ids) {
            pointerUp(id)
        }
        activePointers.clear()
        bridge.releaseAllPointers()
    }

    private fun pointerDown(pointerId: Int, x: Float, y: Float, normX: Float, normY: Float): Boolean {
        if (config.isForbiddenTap(normX, normY)) return false
        val wasEmpty = activePointers.isEmpty()
        if (wasEmpty) {
            currentDownTime = bridge.uptimeMs()
        }
        activePointers[pointerId] = ActivePointer(x, y)
        val idx = indexOfPointer(pointerId)
        val action = if (wasEmpty) {
            ACTION_DOWN
        } else {
            ACTION_POINTER_DOWN or (idx shl ACTION_POINTER_INDEX_SHIFT)
        }
        return dispatchCurrentSnapshot(action)
    }

    private fun pointerMove(pointerId: Int, x: Float, y: Float, normX: Float, normY: Float): Boolean {
        if (config.isForbiddenTap(normX, normY)) return false
        val ptr = activePointers[pointerId] ?: return false
        ptr.x = x
        ptr.y = y
        return dispatchCurrentSnapshot(ACTION_MOVE)
    }

    private fun pointerUp(pointerId: Int): Boolean {
        val idx = indexOfPointer(pointerId)
        if (idx < 0) return true
        val action = if (activePointers.size == 1) {
            ACTION_UP
        } else {
            ACTION_POINTER_UP or (idx shl ACTION_POINTER_INDEX_SHIFT)
        }
        val ok = dispatchCurrentSnapshot(action)
        activePointers.remove(pointerId)
        return ok
    }

    private fun indexOfPointer(pointerId: Int): Int {
        var i = 0
        for (key in activePointers.keys) {
            if (key == pointerId) return i
            i++
        }
        return -1
    }

    private fun dispatchCurrentSnapshot(action: Int): Boolean {
        val count = activePointers.size
        if (count == 0) return true
        val ids = IntArray(count)
        val xs = FloatArray(count)
        val ys = FloatArray(count)
        var i = 0
        for ((id, pt) in activePointers) {
            ids[i] = id
            xs[i] = pt.x
            ys[i] = pt.y
            i++
        }
        return bridge.injectMultiTouch(ids, xs, ys, action, currentDownTime)
    }
}
