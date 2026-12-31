package com.skpai.local.ui

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.ServiceConnection
import android.content.pm.ServiceInfo
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.BatteryManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.os.SystemClock
import android.view.Surface
import android.view.WindowManager
import androidx.core.app.NotificationCompat
import com.skpai.local.BuildConfig
import com.skpai.local.brain.CombatAction
import com.skpai.local.brain.CombatTacticsEngine
import com.skpai.local.brain.FrameStackBuffer
import com.skpai.local.brain.LiteRtCombatPolicy
import com.skpai.local.brain.MasterFsm
import com.skpai.local.config.SkpConfig
import com.skpai.local.config.SkpConfigRepository
import com.skpai.local.io.ISkpShizukuService
import com.skpai.local.io.ITouchEventCallback
import com.skpai.local.io.MediaProjectionCapture
import com.skpai.local.io.MultiTouchController
import com.skpai.local.io.NormPoint
import com.skpai.local.io.SkpUserService
import com.skpai.local.io.TouchCoordinateMapper
import com.skpai.local.io.TouchInjectionBridge
import com.skpai.local.recorder.CompactDatasetRecorder
import com.skpai.local.safety.DeviceTelemetry
import com.skpai.local.safety.Humanizer
import com.skpai.local.safety.OvernightWatchdog
import com.skpai.local.safety.ReflexAndStuckGuard
import com.skpai.local.safety.WatchdogAction
import com.skpai.local.vision.EnemyDetector
import com.skpai.local.vision.GameState
import com.skpai.local.vision.HudAndStateAnalyzer
import com.skpai.local.vision.LootBeamDetector
import com.skpai.local.vision.MinimapNavigator
import com.skpai.local.vision.VisionSnapshot
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import org.opencv.android.OpenCVLoader
import rikka.shizuku.Shizuku
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

class SkpBotForegroundService : Service(), OverlayActionsListener {

    companion object {
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_RESULT_DATA = "result_data"
        private const val CHANNEL_ID = "skp_local_ai_channel"
        private const val NOTIFICATION_ID = 4201
        private const val KEY_VOLUMEDOWN = 114
        private const val KEY_VOLUMEUP = 115
    }

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var mainLoopJob: Job? = null

    private lateinit var config: SkpConfig
    private var openCvReady = false
    private var mediaProjection: MediaProjection? = null
    private var capture: MediaProjectionCapture? = null
    private var overlay: FloatingOverlayController? = null
    private var wakeLock: PowerManager.WakeLock? = null

    private var shizukuService: ISkpShizukuService? = null
    private var userServiceArgs: Shizuku.UserServiceArgs? = null
    private lateinit var multiTouch: MultiTouchController

    private var hudAnalyzer: HudAndStateAnalyzer? = null
    private val minimapNavigator = MinimapNavigator()
    private val enemyDetector = EnemyDetector()
    private val lootDetector = LootBeamDetector()
    private val combatPolicy = LiteRtCombatPolicy()
    private val combatTactics = CombatTacticsEngine()
    private lateinit var frameStack: FrameStackBuffer
    private lateinit var fsm: MasterFsm
    private lateinit var reflexGuard: ReflexAndStuckGuard
    private lateinit var humanizer: Humanizer
    private lateinit var watchdog: OvernightWatchdog
    private lateinit var recorder: CompactDatasetRecorder

    private val shizukuBinderListener = Shizuku.OnBinderReceivedListener {
        bindShizukuUserService()
    }

    private val botRunning = AtomicBoolean(false)
    private val daggerTakeover = AtomicBoolean(false)
    private val overnightDimEnabled = AtomicBoolean(false)
    private val debugVisible = AtomicBoolean(false)
    private val buttonTapBusy = AtomicBoolean(false)
    private var savedBrightness: Int? = null

    // Live fingers captured from /dev/input/event4 (fts_ts) for recording & DAgger
    private val liveTouchSlots = ConcurrentHashMap<Int, NormPoint>()
    @Volatile
    private var activeJoySlot: Int = -1
    @Volatile
    private var floatingJoyAnchor: NormPoint? = null
    private var prevJoyDx = 0f
    private var prevJoyDy = 0f
    private var lastFgCheckMs = 0L
    private var cachedFgPackage = ""

    private val touchBridge = object : TouchInjectionBridge {
        override fun injectMultiTouch(
            pointerIds: IntArray,
            xs: FloatArray,
            ys: FloatArray,
            action: Int,
            downTime: Long
        ): Boolean {
            return runCatching {
                shizukuService?.injectMultiTouch(pointerIds, xs, ys, action, downTime) ?: false
            }.getOrDefault(false)
        }

        override fun releaseAllPointers() {
            runCatching { shizukuService?.releaseAllPointers() }
        }

        override fun uptimeMs(): Long = SystemClock.uptimeMillis()
    }

    private val touchCallback = object : ITouchEventCallback.Stub() {
        override fun onTouchSlotEvent(
            timestampMs: Long,
            slot: Int,
            trackingId: Int,
            rawX: Int,
            rawY: Int,
            down: Boolean
        ) {
            if (!down || trackingId < 0) {
                liveTouchSlots.remove(slot)
                if (slot == activeJoySlot) {
                    activeJoySlot = -1
                    floatingJoyAnchor = null
                }
                return
            }
            val rotation = currentDisplayRotation()
            val pt = TouchCoordinateMapper.rawToNormalized(
                rawX = rawX,
                rawY = rawY,
                rawMaxX = config.inputDevices.rawMaxX,
                rawMaxY = config.inputDevices.rawMaxY,
                surfaceRotation = rotation
            )
            val wasDown = liveTouchSlots.containsKey(slot)
            liveTouchSlots[slot] = pt
            // Capture dynamic floating joystick anchor on initial left-half touch-down
            if (!wasDown && pt.x < 0.45f && activeJoySlot == -1) {
                activeJoySlot = slot
                floatingJoyAnchor = pt
            }
        }

        override fun onHardwareKey(keyCode: Int, down: Boolean, timestampMs: Long) {
            if (!down) return
            when (keyCode) {
                KEY_VOLUMEDOWN -> onEmergencyStop()
                KEY_VOLUMEUP -> onToggleDaggerTakeover()
            }
        }
    }

    private val shizukuConnection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
            if (service != null && service.pingBinder()) {
                shizukuService = ISkpShizukuService.Stub.asInterface(service)
                runCatching {
                    shizukuService?.startInputListeners(
                        config.inputDevices.touchDevice,
                        config.inputDevices.volDownDevice,
                        config.inputDevices.volUpDevice,
                        touchCallback
                    )
                }
            }
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            shizukuService = null
        }
    }

    override fun onCreate() {
        super.onCreate()
        config = SkpConfigRepository.loadOrCreate(this)
        openCvReady = runCatching { OpenCVLoader.initLocal() }.getOrDefault(false) ||
            runCatching {
                System.loadLibrary("opencv_java4")
                true
            }.getOrDefault(false)
        if (openCvReady) {
            hudAnalyzer = HudAndStateAnalyzer()
        }

        frameStack = FrameStackBuffer(config.modelInputWidth, config.modelInputHeight, config.frameStackSize)
        fsm = MasterFsm(config)
        reflexGuard = ReflexAndStuckGuard(config)
        humanizer = Humanizer(config)
        watchdog = OvernightWatchdog(config)
        recorder = CompactDatasetRecorder(config)

        val (sw, sh) = landscapeScreenSize()
        multiTouch = MultiTouchController(touchBridge, config, sw, sh)
        combatPolicy.loadFromFile(config.modelFile())

        createNotificationChannel()
        acquireWakeLock()
        Shizuku.addBinderReceivedListenerSticky(shizukuBinderListener)
        bindShizukuUserService()

        overlay = FloatingOverlayController(this, this, config).also { it.show() }
    }

    @Suppress("DEPRECATION")
    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        startForegroundCompat()

        val resultCode = intent?.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED) ?: Activity.RESULT_CANCELED
        val resultData = intent?.getParcelableExtra<Intent>(EXTRA_RESULT_DATA)
        if (resultCode == Activity.RESULT_OK && resultData != null) {
            val mgr = getSystemService(MediaProjectionManager::class.java)
            mediaProjection?.stop()
            mediaProjection = mgr.getMediaProjection(resultCode, resultData)?.apply {
                registerCallback(object : MediaProjection.Callback() {
                    override fun onStop() {
                        onEmergencyStop()
                    }
                }, null)
            }
            val density = resources.displayMetrics.densityDpi
            capture?.stop()
            capture = MediaProjectionCapture(config.captureWidth, config.captureHeight, density).apply {
                mediaProjection?.let { start(it) }
            }
            startMainLoop()
        }
        return START_STICKY
    }

    private fun startForegroundCompat() {
        val notification = buildNotification("SKP Local AI sẵn sàng (Shizuku + LiteRT 2.5 GPU)")
        when {
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE -> {
                startForeground(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION or ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE
                )
            }
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q -> {
                startForeground(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
                )
            }
            else -> startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun startMainLoop() {
        mainLoopJob?.cancel()
        mainLoopJob = serviceScope.launch {
            var targetFps = config.overnight.targetFpsNormal
            var lastLoopNs = System.nanoTime()
            var smoothedFps = targetFps.toFloat()

            while (isActive) {
                val loopStartNs = System.nanoTime()
                val nowMs = System.currentTimeMillis()
                val frame = capture?.getLatestFrame()

                if (frame != null && openCvReady) {
                    val analyzer = hudAnalyzer ?: continue
                    val (sw, sh) = landscapeScreenSize()
                    multiTouch.updateConfig(config, sw, sh)

                    val hsv = analyzer.convertBitmapToHsv(frame.bitmap)
                    val hud = analyzer.analyzeHud(hsv, config)
                    val minimap = minimapNavigator.analyze(hsv, hud, config, nowMs)
                    val overlayRect = overlay?.getOverlayNormRect(sw, sh)
                    val enemy = enemyDetector.detect(hsv, hud, config, overlayRect, nowMs)
                    val loot = if (!enemy.detected && hud.inDungeon) {
                        lootDetector.detect(hsv, config)
                    } else {
                        lootDetector.reset()
                        null
                    }
                    val snapshot = VisionSnapshot(nowMs, hud, minimap, loot, enemy)
                    frameStack.pushBitmap(frame.bitmap)

                    val aux9 = CombatAction.buildAuxState9(hud, prevJoyDx, prevJoyDy)

                    // 1. Recording / DAgger Takeover logging
                    if (recorder.isRecording || daggerTakeover.get()) {
                        val encoded = TouchCoordinateMapper.encodeActiveFingers(
                            liveTouchSlots.values,
                            config.controls,
                            floatingJoyAnchor
                        )
                        recorder.recordFrameIfDue(
                            bitmap = frame.bitmap,
                            action = encoded,
                            auxState9 = aux9,
                            state = fsm.currentState,
                            isDaggerCorrection = daggerTakeover.get(),
                            nowMs = nowMs
                        )
                    }

                    // 2. Telemetry & Overnight Watchdog
                    val telemetry = readBatteryTelemetry()
                    if (nowMs - lastFgCheckMs >= 15_000L) {
                        lastFgCheckMs = nowMs
                        cachedFgPackage = runCatching { shizukuService?.foregroundPackage.orEmpty() }.getOrDefault("")
                    }

                    var statusNote = if (botRunning.get()) "Running" else "Paused"
                    var outJoyDx = 0f
                    var outJoyDy = 0f

                    if (botRunning.get() && !daggerTakeover.get()) {
                        val wd = watchdog.evaluate(
                            telemetry = telemetry,
                            currentDHash = frame.dHash,
                            foregroundPackage = cachedFgPackage,
                            isInPlannedBreak = fsm.currentState == GameState.COOLDOWN_BREAK,
                            nowMs = nowMs
                        )
                        targetFps = wd.targetFps.coerceAtLeast(1)

                        when (wd.action) {
                            WatchdogAction.EMERGENCY_STOP -> {
                                statusNote = wd.reason
                                postAlertNotification("SKP-AI Dừng khẩn cấp", wd.reason)
                                stopBotExecution()
                            }
                            WatchdogAction.RESTART_GAME -> {
                                statusNote = "Watchdog restart: ${wd.reason}"
                                multiTouch.releaseAll()
                                runCatching {
                                    shizukuService?.forceStopPackage(config.targetPackage)
                                    delay(1500L)
                                    shizukuService?.launchComponent(config.targetLauncher)
                                }
                                fsm.reset(nowMs)
                                delay(4000L)
                            }
                            WatchdogAction.TAP_RECONNECT_FREEZE -> {
                                statusNote = wd.reason
                                tapCircleHumanized(config.controls.reconnectConfirm)
                            }
                            else -> {
                                val breakMs = if (fsm.currentState == GameState.TOWN) {
                                    humanizer.pollScheduledBreakMs(fsm.completedRuns, nowMs)
                                } else {
                                    0L
                                }
                                val rawCmd = fsm.step(
                                    vision = snapshot,
                                    combatActionProvider = {
                                        val neural = if (combatPolicy.isLoaded()) {
                                            combatPolicy.predict(frameStack.buildStackedTensor(), aux9)
                                        } else {
                                            CombatAction.IDLE
                                        }
                                        combatTactics.decide(neural, snapshot, nowMs)
                                    },
                                    thermalCooldownRequested = wd.action == WatchdogAction.PAUSE_THERMAL_COOLDOWN,
                                    humanizerBreakMs = breakMs
                                )
                                if (rawCmd.newMapEntered) {
                                    minimapNavigator.notifyNewMapRender(nowMs)
                                    combatTactics.reset()
                                }
                                if (rawCmd.combatJustCleared) {
                                    minimapNavigator.onCombatCleared()
                                }

                                val guarded = reflexGuard.apply(rawCmd, snapshot)
                                if (guarded.newlyStuckDetected) {
                                    minimapNavigator.onWallStuck(rawCmd.joyDx, rawCmd.joyDy, nowMs)
                                }
                                val cmd = guarded.command
                                statusNote = cmd.note

                                val (sDx, sDy) = humanizer.smoothJoystick(cmd.joyDx, cmd.joyDy)
                                outJoyDx = sDx
                                outJoyDy = sDy
                                prevJoyDx = sDx
                                prevJoyDy = sDy

                                multiTouch.setJoystickVector(sDx, sDy)

                                if (guarded.triggerHpPotion) {
                                    launchNonBlockingTap(config.controls.hpPotion, slotOffset = 2)
                                } else if (guarded.triggerMpPotion) {
                                    launchNonBlockingTap(config.controls.mpPotion, slotOffset = 2)
                                } else if (cmd.tapTarget != null) {
                                    launchNonBlockingTap(cmd.tapTarget, slotOffset = 1)
                                } else if (cmd.tapInteract) {
                                    launchNonBlockingTap(config.controls.interact, slotOffset = 1)
                                } else {
                                    dispatchPolicyButtons(cmd.policyButtons)
                                }
                            }
                        }
                    } else if (daggerTakeover.get()) {
                        statusNote = "DAgger Takeover (Bạn điều khiển để sửa lỗi)"
                    }

                    val dtMs = (System.nanoTime() - lastLoopNs) / 1_000_000f
                    lastLoopNs = System.nanoTime()
                    if (dtMs > 0f) {
                        smoothedFps = smoothedFps * 0.85f + (1000f / dtMs) * 0.15f
                    }

                    overlay?.updateState(
                        OverlayHudState(
                            running = botRunning.get(),
                            recording = recorder.isRecording,
                            daggerTakeover = daggerTakeover.get(),
                            overnightDim = overnightDimEnabled.get(),
                            debugVisible = debugVisible.get(),
                            gameState = fsm.currentState,
                            accelerator = combatPolicy.activeAccelerator,
                            fps = smoothedFps,
                            inferMs = combatPolicy.lastInferenceMs,
                            tempC = telemetry.batteryTempC,
                            completedRuns = fsm.completedRuns,
                            recordedFrames = recorder.recordedFramesCount,
                            note = statusNote,
                            joyDx = outJoyDx,
                            joyDy = outJoyDy,
                            minimap = minimap,
                            loot = loot,
                            enemy = enemy
                        )
                    )
                }

                val targetPeriodMs = (1000L / targetFps.coerceIn(1, 20))
                val spentMs = (System.nanoTime() - loopStartNs) / 1_000_000L
                val sleepMs = (targetPeriodMs - spentMs).coerceAtLeast(8L)
                delay(sleepMs)
            }
        }
    }

    private fun dispatchPolicyButtons(flags: BooleanArray) {
        val btns = config.controls.policyButtons()
        // Priority: Dash (5) > Skills (1..4) > Swap (6) > Attack (0) so Attack never starves Skills or Dash
        val priorityOrder = intArrayOf(5, 1, 2, 3, 4, 6, 0)
        for (idx in priorityOrder) {
            if (idx < flags.size && flags[idx] && idx in btns.indices) {
                launchNonBlockingTap(btns[idx], slotOffset = 0)
                return
            }
        }
    }

    private fun launchNonBlockingTap(circle: com.skpai.local.config.ControlCircle, slotOffset: Int = 0) {
        if (!buttonTapBusy.compareAndSet(false, true)) return
        serviceScope.launch {
            try {
                tapCircleHumanized(circle, slotOffset)
            } finally {
                buttonTapBusy.set(false)
            }
        }
    }

    private suspend fun tapCircleHumanized(circle: com.skpai.local.config.ControlCircle, slotOffset: Int = 0) {
        val (jx, jy) = humanizer.randomTapJitterPx()
        val ok = multiTouch.buttonDown(slotOffset, circle.x, circle.y, jx, jy)
        if (ok) {
            delay(humanizer.randomTapHoldMs())
            multiTouch.buttonUp(slotOffset)
        }
    }

    override fun onToggleRun() {
        val next = !botRunning.get()
        botRunning.set(next)
        if (!next) {
            multiTouch.releaseAll()
        } else {
            daggerTakeover.set(false)
            val now = System.currentTimeMillis()
            watchdog.reset(now)
            reflexGuard.reset()
            enemyDetector.reset()
            combatTactics.reset()
            minimapNavigator.resetTracking()
        }
    }

    override fun onToggleRecord() {
        if (recorder.isRecording) {
            val count = recorder.recordedFramesCount
            val zip = recorder.stopAndZip()
            val msg = if (zip != null) "Đã lưu dataset: ${zip.name} ($count frames)" else "Dừng REC ($count frames)"
            postAlertNotification("SKP-AI Dataset", msg)
            android.os.Handler(android.os.Looper.getMainLooper()).post {
                android.widget.Toast.makeText(this, msg, android.widget.Toast.LENGTH_LONG).show()
            }
        } else {
            val dir = recorder.startSession("session")
            val msg = if (dir != null) "Đang ghi REC (10 FPS) -> ${dir.name}" else "Lỗi tạo thư mục datasets/ (kiểm tra quyền Bộ nhớ)"
            android.os.Handler(android.os.Looper.getMainLooper()).post {
                android.widget.Toast.makeText(this, msg, android.widget.Toast.LENGTH_SHORT).show()
            }
        }
    }

    override fun onToggleDaggerTakeover() {
        val next = !daggerTakeover.get()
        daggerTakeover.set(next)
        if (next) {
            multiTouch.releaseAll()
            if (!recorder.isRecording) {
                recorder.startSession("dagger_round")
            }
        } else {
            if (recorder.isRecording) {
                val zip = recorder.stopAndZip()
                postAlertNotification("Đã lưu DAgger", zip?.name ?: "Hoàn tất")
            }
        }
    }

    override fun onToggleOvernightMode() {
        val enable = !overnightDimEnabled.get()
        overnightDimEnabled.set(enable)
        serviceScope.launch {
            if (enable) {
                if (savedBrightness == null) {
                    savedBrightness = runCatching { shizukuService?.hardwareBrightness }.getOrNull()
                }
                runCatching { shizukuService?.setHardwareBrightness(config.overnight.dimBrightnessLevel) }
            } else {
                restoreBrightness()
            }
        }
    }

    override fun onToggleDebug() {
        debugVisible.set(!debugVisible.get())
    }

    override fun onTestMultiTouch() {
        serviceScope.launch {
            botRunning.set(false)
            multiTouch.releaseAll()
            val steps = 36
            for (i in 0 until steps) {
                val angle = (2.0 * PI * i) / steps
                multiTouch.setJoystickVector(cos(angle).toFloat(), sin(angle).toFloat())
                if (i % 6 == 0) {
                    tapCircleHumanized(config.controls.attack, slotOffset = 0)
                } else {
                    delay(75L)
                }
            }
            multiTouch.releaseAll()
        }
    }

    override fun onReloadConfigAndModel() {
        serviceScope.launch {
            config = SkpConfigRepository.loadOrCreate(this@SkpBotForegroundService)
            fsm.updateConfig(config)
            reflexGuard.updateConfig(config)
            humanizer.updateConfig(config)
            watchdog.updateConfig(config)
            overlay?.updateConfig(config)
            combatPolicy.loadFromFile(config.modelFile())
        }
    }

    override fun onEmergencyStop() {
        stopBotExecution()
        if (recorder.isRecording) {
            recorder.stopAndZip()
        }
        restoreBrightness()
        stopSelf()
    }

    private fun stopBotExecution() {
        botRunning.set(false)
        daggerTakeover.set(false)
        multiTouch.releaseAll()
    }

    private fun restoreBrightness() {
        val old = savedBrightness ?: return
        savedBrightness = null
        overnightDimEnabled.set(false)
        runCatching { shizukuService?.setHardwareBrightness(old) }
    }

    @Synchronized
    private fun bindShizukuUserService() {
        if (shizukuService != null || userServiceArgs != null) return
        if (!runCatching { Shizuku.pingBinder() }.getOrDefault(false)) return
        if (runCatching { Shizuku.checkSelfPermission() != android.content.pm.PackageManager.PERMISSION_GRANTED }.getOrDefault(true)) return
        val args = Shizuku.UserServiceArgs(
            ComponentName(BuildConfig.APPLICATION_ID, SkpUserService::class.java.name)
        )
            .daemon(false)
            .processNameSuffix("skp_io")
            .debuggable(BuildConfig.DEBUG)
            .version(BuildConfig.VERSION_CODE)
        userServiceArgs = args
        runCatching { Shizuku.bindUserService(args, shizukuConnection) }
    }

    private fun readBatteryTelemetry(): DeviceTelemetry {
        val intent = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val tempTenths = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 300) ?: 300
        val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, 100) ?: 100
        val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100)?.coerceAtLeast(1) ?: 100
        val plugged = intent?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0
        return DeviceTelemetry(
            batteryTempC = tempTenths / 10.0f,
            batteryPct = (level * 100) / scale,
            isCharging = plugged != 0
        )
    }

    @Suppress("DEPRECATION")
    private fun currentDisplayRotation(): Int {
        val wm = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        return runCatching { wm.defaultDisplay.rotation }.getOrDefault(Surface.ROTATION_90)
    }

    private fun landscapeScreenSize(): Pair<Int, Int> {
        val dm = resources.displayMetrics
        val w = maxOf(dm.widthPixels, dm.heightPixels)
        val h = minOf(dm.widthPixels, dm.heightPixels)
        return w to h
    }

    private fun acquireWakeLock() {
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "SkpLocalAi::OvernightWakeLock").apply {
            setReferenceCounted(false)
            acquire(10 * 60 * 60 * 1000L) // up to 10h overnight session
        }
    }

    private fun createNotificationChannel() {
        val mgr = getSystemService(NotificationManager::class.java)
        val channel = NotificationChannel(
            CHANNEL_ID,
            "SKP Local AI Engine",
            NotificationManager.IMPORTANCE_LOW
        )
        mgr.createNotificationChannel(channel)
    }

    private fun buildNotification(text: String): Notification {
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("SKP Local AI")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_media_play)
            .setOngoing(true)
            .build()
    }

    private fun postAlertNotification(title: String, msg: String) {
        val mgr = getSystemService(NotificationManager::class.java)
        val notif = NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle(title)
            .setContentText(msg)
            .setSmallIcon(android.R.drawable.ic_dialog_info)
            .build()
        mgr.notify(NOTIFICATION_ID + 1, notif)
    }

    override fun onDestroy() {
        stopBotExecution()
        restoreBrightness()
        mainLoopJob?.cancel()
        serviceScope.cancel()
        overlay?.hide()
        capture?.stop()
        mediaProjection?.stop()
        combatPolicy.close()
        minimapNavigator.release()
        hudAnalyzer?.release()
        hudAnalyzer = null
        Shizuku.removeBinderReceivedListener(shizukuBinderListener)
        runCatching { shizukuService?.stopInputListeners() }
        userServiceArgs?.let { runCatching { Shizuku.unbindUserService(it, shizukuConnection, true) } }
        runCatching {
            if (wakeLock?.isHeld == true) wakeLock?.release()
        }
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null
}
