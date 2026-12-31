package com.skpai.local

import com.skpai.local.config.ControlsConfig
import com.skpai.local.io.NormPoint
import com.skpai.local.io.TouchCoordinateMapper
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class TouchCoordinateMapperTest {

    @Test
    fun rotation90And270TransformExactBounds() {
        // Redmi K30 Pro fts_ts raw portrait bounds: X=0..1079, Y=0..2399
        val topLeft90 = TouchCoordinateMapper.rawToNormalized(
            rawX = 1079, rawY = 0, rawMaxX = 1079, rawMaxY = 2399, surfaceRotation = 1
        )
        assertEquals(0f, topLeft90.x, 1e-4f)
        assertEquals(0f, topLeft90.y, 1e-4f)

        val bottomRight90 = TouchCoordinateMapper.rawToNormalized(
            rawX = 0, rawY = 2399, rawMaxX = 1079, rawMaxY = 2399, surfaceRotation = 1
        )
        assertEquals(1f, bottomRight90.x, 1e-4f)
        assertEquals(1f, bottomRight90.y, 1e-4f)

        // Reverse landscape (ROTATION_270) flips both axes cleanly
        val topLeft270 = TouchCoordinateMapper.rawToNormalized(
            rawX = 0, rawY = 2399, rawMaxX = 1079, rawMaxY = 2399, surfaceRotation = 3
        )
        assertEquals(0f, topLeft270.x, 1e-4f)
        assertEquals(0f, topLeft270.y, 1e-4f)
    }

    @Test
    fun joystick17ClassRoundTrip() {
        assertEquals(0, TouchCoordinateMapper.vectorToJoyClass(0.05f, -0.05f))
        assertEquals(1, TouchCoordinateMapper.vectorToJoyClass(1.0f, 0.0f))   // 0 deg (Right)
        assertEquals(5, TouchCoordinateMapper.vectorToJoyClass(0.0f, 1.0f))   // 90 deg (Down)
        assertEquals(9, TouchCoordinateMapper.vectorToJoyClass(-1.0f, 0.0f))  // 180 deg (Left)
        assertEquals(13, TouchCoordinateMapper.vectorToJoyClass(0.0f, -1.0f)) // 270 deg (Up)

        for (cls in 1..16) {
            val (dx, dy) = TouchCoordinateMapper.joyClassToVector(cls)
            assertEquals(cls, TouchCoordinateMapper.vectorToJoyClass(dx, dy))
        }
    }

    @Test
    fun encodesSimultaneousJoystickAndSkillButtons() {
        val controls = ControlsConfig()
        val joyDragRight = NormPoint(controls.joystick.x + controls.joystick.radius, controls.joystick.y)
        val attackTap = NormPoint(controls.attack.x, controls.attack.y)
        val skill2Tap = NormPoint(controls.skill2.x, controls.skill2.y)

        val encoded = TouchCoordinateMapper.encodeActiveFingers(
            listOf(joyDragRight, attackTap, skill2Tap),
            controls
        )
        assertEquals(1, encoded.joyClass)
        assertTrue(abs(encoded.joyDx - 1f) < 0.05f)
        assertEquals(1, encoded.buttons[0]) // attack
        assertEquals(0, encoded.buttons[1]) // skill1
        assertEquals(1, encoded.buttons[2]) // skill2
    }

    @Test
    fun encodesDynamicFloatingJoystickAnchor() {
        val controls = ControlsConfig()
        val anchor = NormPoint(0.22f, 0.80f)
        val dragLeft = NormPoint(anchor.x - controls.joystick.radius * 0.9f, anchor.y)
        val encoded = TouchCoordinateMapper.encodeActiveFingers(
            listOf(dragLeft),
            controls,
            floatingJoyAnchor = anchor
        )
        assertEquals(9, encoded.joyClass) // 180 deg Left
        assertTrue(encoded.joyDx < -0.9f)
    }
}
