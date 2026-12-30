package com.skpai.local

import com.skpai.local.config.SkpConfig
import com.skpai.local.io.MultiTouchController
import com.skpai.local.io.TouchInjectionBridge
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MultiTouchControllerTest {

    private class FakeBridge : TouchInjectionBridge {
        val actions = mutableListOf<Pair<Int, List<Int>>>()
        var now = 1000L

        override fun injectMultiTouch(
            pointerIds: IntArray,
            xs: FloatArray,
            ys: FloatArray,
            action: Int,
            downTime: Long
        ): Boolean {
            actions += action to pointerIds.toList()
            return true
        }

        override fun releaseAllPointers() {
            actions += -1 to emptyList()
        }

        override fun uptimeMs(): Long = now
    }

    @Test
    fun concurrentJoystickAndSkillTapKeepsJoystickHeld() {
        val bridge = FakeBridge()
        val cfg = SkpConfig()
        val ctrl = MultiTouchController(bridge, cfg, 2400, 1080)

        assertTrue(ctrl.setJoystickVector(1f, 0f))
        assertTrue(ctrl.hasPointer(MultiTouchController.POINTER_JOYSTICK))
        assertEquals(1, ctrl.activePointerCount())

        // Press Attack while joystick is held -> must emit ACTION_POINTER_DOWN with 2 pointers
        assertTrue(ctrl.buttonDown(0, cfg.controls.attack.x, cfg.controls.attack.y))
        assertEquals(2, ctrl.activePointerCount())
        val lastDown = bridge.actions.last()
        assertEquals(listOf(0, 1), lastDown.second)
        assertEquals(MultiTouchController.ACTION_POINTER_DOWN, lastDown.first and 0xFF)

        // Release Attack -> joystick pointer 0 MUST remain active
        assertTrue(ctrl.buttonUp(0))
        assertTrue(ctrl.hasPointer(MultiTouchController.POINTER_JOYSTICK))
        assertEquals(1, ctrl.activePointerCount())
    }

    @Test
    fun hardBlocksGemReviveForbiddenZone() {
        val bridge = FakeBridge()
        val cfg = SkpConfig()
        val ctrl = MultiTouchController(bridge, cfg, 2400, 1080)

        // Inside gem_revive_button_guard (0.53..0.76, 0.67..0.84)
        assertFalse(ctrl.buttonDown(0, 0.64f, 0.75f))
        assertEquals(0, bridge.actions.size)

        // Return to Town button MUST be allowed
        assertTrue(ctrl.buttonDown(0, cfg.controls.deathReturnTown.x, cfg.controls.deathReturnTown.y))
        assertEquals(1, bridge.actions.size)
    }
}
