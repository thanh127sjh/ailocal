package com.skpai.local.io

import android.annotation.SuppressLint
import android.os.Build
import android.os.IBinder
import android.os.SystemClock
import android.view.Display
import android.view.InputDevice
import android.view.InputEvent
import android.view.MotionEvent
import androidx.annotation.Keep
import org.lsposed.hiddenapibypass.HiddenApiBypass
import java.io.BufferedReader
import java.io.File
import java.io.FileInputStream
import java.io.InputStreamReader
import java.lang.reflect.Method
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.concurrent.thread
import kotlin.system.exitProcess

/**
 * Shizuku UserService running under uid=2000 (shell, group input/adb) on Android 12 MIUI.
 * Provides:
 * - Zero-lag true multi-touch injection via hidden IInputManager.injectInputEvent
 * - Binary 24-byte Linux input_event reader for /dev/input/event4 (fts_ts) + event1/event5 (VolDown/VolUp)
 * - Hardware AMOLED brightness control & Watchdog package management
 */
@Keep
class SkpUserService : ISkpShizukuService.Stub() {

    companion object {
        private const val INJECT_INPUT_EVENT_MODE_ASYNC = 0

        // Linux input event constants (aarch64 struct input_event = 24 bytes)
        private const val STRUCT_INPUT_EVENT_SIZE = 24
        private const val EV_SYN = 0x00
        private const val EV_KEY = 0x01
        private const val EV_ABS = 0x03
        private const val SYN_REPORT = 0x00
        private const val ABS_MT_SLOT = 0x2f
        private const val ABS_MT_POSITION_X = 0x35
        private const val ABS_MT_POSITION_Y = 0x36
        private const val ABS_MT_TRACKING_ID = 0x39
    }

    private var iInputManager: Any? = null
    private var injectMethod: Method? = null
    private var setDisplayIdMethod: Method? = null

    private val listening = AtomicBoolean(false)
    private val listenerThreads = mutableListOf<Thread>()

    init {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            runCatching { HiddenApiBypass.addHiddenApiExemptions("") }
        }
        initInputManagerReflection()
    }

    @SuppressLint("PrivateApi")
    private fun initInputManagerReflection() {
        runCatching {
            val smClass = Class.forName("android.os.ServiceManager")
            val getService = smClass.getMethod("getService", String::class.java)
            val binder = getService.invoke(null, "input") as? IBinder ?: return
            val stubClass = Class.forName("android.hardware.input.IInputManager\$Stub")
            val asInterface = stubClass.getMethod("asInterface", IBinder::class.java)
            val mgr = asInterface.invoke(null, binder) ?: return
            iInputManager = mgr
            injectMethod = mgr.javaClass.getMethod(
                "injectInputEvent",
                InputEvent::class.java,
                Int::class.javaPrimitiveType
            )
            setDisplayIdMethod = runCatching {
                MotionEvent::class.java.getMethod("setDisplayId", Int::class.javaPrimitiveType)
            }.getOrNull()
        }
    }

    override fun destroy() {
        stopInputListeners()
        exitProcess(0)
    }

    override fun isAlive(): Boolean = iInputManager != null && injectMethod != null

    override fun injectMultiTouch(
        pointerIds: IntArray?,
        xs: FloatArray?,
        ys: FloatArray?,
        action: Int,
        downTime: Long
    ): Boolean {
        val mgr = iInputManager ?: return false
        val method = injectMethod ?: return false
        if (pointerIds == null || xs == null || ys == null || pointerIds.isEmpty()) return false

        val count = minOf(pointerIds.size, xs.size, ys.size)
        val props = Array(count) { i ->
            MotionEvent.PointerProperties().apply {
                id = pointerIds[i]
                toolType = MotionEvent.TOOL_TYPE_FINGER
            }
        }
        val coords = Array(count) { i ->
            MotionEvent.PointerCoords().apply {
                x = xs[i]
                y = ys[i]
                pressure = 1.0f
                size = 1.0f
            }
        }

        val now = SystemClock.uptimeMillis()
        val event = MotionEvent.obtain(
            downTime,
            now,
            action,
            count,
            props,
            coords,
            0,
            0,
            1.0f,
            1.0f,
            0,
            0,
            InputDevice.SOURCE_TOUCHSCREEN,
            0
        )
        return try {
            runCatching { setDisplayIdMethod?.invoke(event, Display.DEFAULT_DISPLAY) }
            (method.invoke(mgr, event, INJECT_INPUT_EVENT_MODE_ASYNC) as? Boolean) ?: true
        } catch (_: Throwable) {
            false
        } finally {
            event.recycle()
        }
    }

    override fun releaseAllPointers() {
        val now = SystemClock.uptimeMillis()
        injectMultiTouch(intArrayOf(0), floatArrayOf(0f), floatArrayOf(0f), MotionEvent.ACTION_CANCEL, now)
    }

    override fun startInputListeners(
        touchDevPath: String?,
        volDownDevPath: String?,
        volUpDevPath: String?,
        cb: ITouchEventCallback?
    ): Boolean {
        if (cb == null) return false
        stopInputListeners()
        listening.set(true)

        if (!touchDevPath.isNullOrBlank() && File(touchDevPath).canRead()) {
            listenerThreads += thread(isDaemon = true, name = "skp-touch-reader") {
                readTouchDeviceLoop(touchDevPath, cb)
            }
        }
        listOfNotNull(volDownDevPath, volUpDevPath).distinct().forEach { keyDev ->
            if (File(keyDev).canRead()) {
                listenerThreads += thread(isDaemon = true, name = "skp-key-${File(keyDev).name}") {
                    readKeyDeviceLoop(keyDev, cb)
                }
            }
        }
        return listenerThreads.isNotEmpty()
    }

    override fun stopInputListeners() {
        listening.set(false)
        listenerThreads.forEach { runCatching { it.interrupt() } }
        listenerThreads.clear()
    }

    private fun readTouchDeviceLoop(devPath: String, cb: ITouchEventCallback) {
        val slotTracking = IntArray(10) { -1 }
        val slotX = IntArray(10)
        val slotY = IntArray(10)
        val slotDirty = BooleanArray(10)
        var currentSlot = 0

        runCatching {
            FileInputStream(devPath).use { fis ->
                val buf = ByteArray(STRUCT_INPUT_EVENT_SIZE * 16)
                val bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN)
                while (listening.get()) {
                    val bytesRead = fis.read(buf)
                    if (bytesRead < STRUCT_INPUT_EVENT_SIZE) continue
                    val eventCount = bytesRead / STRUCT_INPUT_EVENT_SIZE
                    for (i in 0 until eventCount) {
                        val base = i * STRUCT_INPUT_EVENT_SIZE
                        val sec = bb.getLong(base)
                        val usec = bb.getLong(base + 8)
                        val type = bb.getShort(base + 16).toInt() and 0xFFFF
                        val code = bb.getShort(base + 18).toInt() and 0xFFFF
                        val value = bb.getInt(base + 20)

                        when (type) {
                            EV_ABS -> when (code) {
                                ABS_MT_SLOT -> currentSlot = value.coerceIn(0, 9)
                                ABS_MT_TRACKING_ID -> {
                                    slotTracking[currentSlot] = value
                                    slotDirty[currentSlot] = true
                                }
                                ABS_MT_POSITION_X -> {
                                    slotX[currentSlot] = value
                                    slotDirty[currentSlot] = true
                                }
                                ABS_MT_POSITION_Y -> {
                                    slotY[currentSlot] = value
                                    slotDirty[currentSlot] = true
                                }
                            }
                            EV_SYN -> if (code == SYN_REPORT) {
                                val tsMs = sec * 1000L + usec / 1000L
                                for (s in 0..9) {
                                    if (slotDirty[s]) {
                                        slotDirty[s] = false
                                        val tid = slotTracking[s]
                                        runCatching {
                                            cb.onTouchSlotEvent(tsMs, s, tid, slotX[s], slotY[s], tid >= 0)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private fun readKeyDeviceLoop(devPath: String, cb: ITouchEventCallback) {
        runCatching {
            FileInputStream(devPath).use { fis ->
                val buf = ByteArray(STRUCT_INPUT_EVENT_SIZE * 8)
                val bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN)
                while (listening.get()) {
                    val bytesRead = fis.read(buf)
                    if (bytesRead < STRUCT_INPUT_EVENT_SIZE) continue
                    val eventCount = bytesRead / STRUCT_INPUT_EVENT_SIZE
                    for (i in 0 until eventCount) {
                        val base = i * STRUCT_INPUT_EVENT_SIZE
                        val sec = bb.getLong(base)
                        val usec = bb.getLong(base + 8)
                        val type = bb.getShort(base + 16).toInt() and 0xFFFF
                        val code = bb.getShort(base + 18).toInt() and 0xFFFF
                        val value = bb.getInt(base + 20)
                        if (type == EV_KEY && (value == 0 || value == 1)) {
                            val tsMs = sec * 1000L + usec / 1000L
                            runCatching { cb.onHardwareKey(code, value == 1, tsMs) }
                        }
                    }
                }
            }
        }
    }

    override fun getHardwareBrightness(): Int {
        val out = execCmd("settings", "get", "system", "screen_brightness").trim()
        return out.toIntOrNull() ?: 322
    }

    override fun setHardwareBrightness(level: Int): Boolean {
        val clamped = level.coerceIn(1, 4095)
        execCmd("settings", "put", "system", "screen_brightness_mode", "0")
        execCmd("settings", "put", "system", "screen_brightness", clamped.toString())
        return true
    }

    override fun getForegroundPackage(): String {
        val out = execCmd("dumpsys", "activity", "activities")
        for (line in out.lineSequence()) {
            if (line.contains("mResumedActivity") || line.contains("topResumedActivity")) {
                val match = Regex("([a-zA-Z0-9_]+(?:\\.[a-zA-Z0-9_]+)+)/").find(line)
                if (match != null) return match.groupValues[1]
            }
        }
        return ""
    }

    override fun launchComponent(componentName: String?): Boolean {
        if (componentName.isNullOrBlank()) return false
        execCmd("am", "start", "-n", componentName)
        return true
    }

    override fun forceStopPackage(packageName: String?): Boolean {
        if (packageName.isNullOrBlank()) return false
        execCmd("am", "force-stop", packageName)
        return true
    }

    private fun execCmd(vararg args: String): String {
        return runCatching {
            val proc = ProcessBuilder(*args).redirectErrorStream(true).start()
            val text = BufferedReader(InputStreamReader(proc.inputStream)).use { it.readText() }
            proc.waitFor()
            text
        }.getOrDefault("")
    }
}
