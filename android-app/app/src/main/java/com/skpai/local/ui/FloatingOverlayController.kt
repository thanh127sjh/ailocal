package com.skpai.local.ui

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.drawable.GradientDrawable
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import com.skpai.local.config.NormRect
import com.skpai.local.config.SkpConfig
import com.skpai.local.vision.EnemyPerception
import com.skpai.local.vision.GameState
import com.skpai.local.vision.LootTarget
import com.skpai.local.vision.MinimapGuidance

data class OverlayHudState(
    val running: Boolean = false,
    val recording: Boolean = false,
    val daggerTakeover: Boolean = false,
    val overnightDim: Boolean = false,
    val debugVisible: Boolean = false,
    val gameState: GameState = GameState.TOWN,
    val accelerator: String = "UNLOADED",
    val fps: Float = 0f,
    val inferMs: Float = 0f,
    val tempC: Float = 0f,
    val completedRuns: Int = 0,
    val recordedFrames: Int = 0,
    val note: String = "Ready",
    val joyDx: Float = 0f,
    val joyDy: Float = 0f,
    val minimap: MinimapGuidance? = null,
    val loot: LootTarget? = null,
    val enemy: EnemyPerception? = null
)

interface OverlayActionsListener {
    fun onToggleRun()
    fun onToggleRecord()
    fun onToggleDaggerTakeover()
    fun onToggleOvernightMode()
    fun onToggleDebug()
    fun onTestMultiTouch()
    fun onReloadConfigAndModel()
    fun onEmergencyStop()
}

/**
 * Compact draggable Floating HUD + optional click-through DebugCanvasView
 * showing ROIs, minimap vector, rare loot reticle, and joystick vector.
 */
class FloatingOverlayController(
    private val context: Context,
    private val listener: OverlayActionsListener,
    private var config: SkpConfig
) {
    private val windowManager = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
    private val mainHandler = Handler(Looper.getMainLooper())

    private var controlRoot: LinearLayout? = null
    private var statusText: TextView? = null
    private var btnRun: Button? = null
    private var btnRec: Button? = null
    private var btnDag: Button? = null
    private var btnNight: Button? = null
    private var btnDbg: Button? = null
    private var debugView: DebugCanvasView? = null
    private var hudState = OverlayHudState()
    @Volatile
    private var overlayLeftPx: Int = 300
    @Volatile
    private var overlayTopPx: Int = 12
    @Volatile
    private var overlayWidthPx: Int = 460
    @Volatile
    private var overlayHeightPx: Int = 220

    fun updateConfig(newConfig: SkpConfig) {
        config = newConfig
        debugView?.updateConfig(newConfig)
    }

    /**
     * Returns live normalized bounds [0..1] of this floating HUD panel so EnemyDetector
     * dynamically masks out our own red STOP button regardless of where the user drags it.
     */
    fun getOverlayNormRect(screenWidth: Int, screenHeight: Int): NormRect? {
        if (controlRoot == null || screenWidth <= 0 || screenHeight <= 0) return null
        val w = screenWidth.toFloat()
        val h = screenHeight.toFloat()
        val left = (overlayLeftPx / w).coerceIn(0f, 0.99f)
        val top = (overlayTopPx / h).coerceIn(0f, 0.99f)
        val right = ((overlayLeftPx + overlayWidthPx) / w).coerceIn(left + 0.01f, 1f)
        val bottom = ((overlayTopPx + overlayHeightPx) / h).coerceIn(top + 0.01f, 1f)
        return NormRect(left, top, right, bottom)
    }

    @SuppressLint("ClickableViewAccessibility")
    fun show() {
        mainHandler.post {
            if (controlRoot != null) return@post

            val root = LinearLayout(context).apply {
                orientation = LinearLayout.VERTICAL
                setPadding(16, 10, 16, 10)
                background = GradientDrawable().apply {
                    setColor(Color.argb(215, 18, 22, 30))
                    cornerRadius = 20f
                    setStroke(2, Color.argb(180, 74, 158, 255))
                }
            }

            val header = TextView(context).apply {
                text = "SKP-AI | Ready"
                setTextColor(Color.WHITE)
                textSize = 11f
                setPadding(4, 2, 4, 6)
            }
            statusText = header
            root.addView(header)

            val row1 = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }
            val row2 = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }

            btnRun = makePillButton("RUN", Color.parseColor("#1B8A5A")) { listener.onToggleRun() }
            btnRec = makePillButton("REC", Color.parseColor("#B54708")) { listener.onToggleRecord() }
            btnDag = makePillButton("DAG", Color.parseColor("#6941C6")) { listener.onToggleDaggerTakeover() }
            btnNight = makePillButton("NIGHT", Color.parseColor("#1D4ED8")) { listener.onToggleOvernightMode() }

            row1.addView(btnRun)
            row1.addView(btnRec)
            row1.addView(btnDag)
            row1.addView(btnNight)

            btnDbg = makePillButton("DBG", Color.parseColor("#334155")) { listener.onToggleDebug() }
            val btnTest = makePillButton("TEST", Color.parseColor("#0F766E")) { listener.onTestMultiTouch() }
            val btnReload = makePillButton("LOAD", Color.parseColor("#475569")) { listener.onReloadConfigAndModel() }
            val btnStop = makePillButton("STOP", Color.parseColor("#DC2626")) { listener.onEmergencyStop() }

            row2.addView(btnDbg)
            row2.addView(btnTest)
            row2.addView(btnReload)
            row2.addView(btnStop)

            root.addView(row1)
            root.addView(row2)

            val params = WindowManager.LayoutParams(
                WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
                PixelFormat.TRANSLUCENT
            ).apply {
                gravity = Gravity.TOP or Gravity.START
                x = 300
                y = 12
            }

            // Drag handle via header TextView
            var initX = 0
            var initY = 0
            var touchX = 0f
            var touchY = 0f
            header.setOnTouchListener { _, ev ->
                when (ev.action) {
                    MotionEvent.ACTION_DOWN -> {
                        initX = params.x
                        initY = params.y
                        touchX = ev.rawX
                        touchY = ev.rawY
                        true
                    }
                    MotionEvent.ACTION_MOVE -> {
                        params.x = initX + (ev.rawX - touchX).toInt()
                        params.y = initY + (ev.rawY - touchY).toInt()
                        overlayLeftPx = params.x
                        overlayTopPx = params.y
                        if (root.width > 0) overlayWidthPx = root.width
                        if (root.height > 0) overlayHeightPx = root.height
                        runCatching { windowManager.updateViewLayout(root, params) }
                        true
                    }
                    else -> false
                }
            }

            root.addOnLayoutChangeListener { v, _, _, _, _, _, _, _, _ ->
                if (v.width > 0) overlayWidthPx = v.width
                if (v.height > 0) overlayHeightPx = v.height
            }

            runCatching {
                windowManager.addView(root, params)
                controlRoot = root
                overlayLeftPx = params.x
                overlayTopPx = params.y
            }
        }
    }

    fun updateState(newState: OverlayHudState) {
        hudState = newState
        mainHandler.post {
            val line = buildString {
                append(newState.gameState.name)
                append(" | ").append(newState.accelerator)
                append(String.format(" | %.0fFPS %.0fms %.1fC", newState.fps, newState.inferMs, newState.tempC))
                append(" | R:").append(newState.completedRuns)
                if (newState.recording) append(" | F:").append(newState.recordedFrames)
                if (newState.note.isNotBlank()) append("\n").append(newState.note)
            }
            statusText?.text = line
            btnRun?.text = if (newState.running) "PAUSE" else "RUN"
            btnRec?.text = if (newState.recording) "REC*" else "REC"
            btnDag?.text = if (newState.daggerTakeover) "DAG*" else "DAG"
            btnNight?.text = if (newState.overnightDim) "NITE*" else "NIGHT"

            setDebugCanvasVisible(newState.debugVisible)
            debugView?.updateHudState(newState)
        }
    }

    private fun setDebugCanvasVisible(visible: Boolean) {
        if (visible && debugView == null) {
            val canvasView = DebugCanvasView(context, config)
            val params = WindowManager.LayoutParams(
                WindowManager.LayoutParams.MATCH_PARENT,
                WindowManager.LayoutParams.MATCH_PARENT,
                WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                    WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                    WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
                PixelFormat.TRANSLUCENT
            )
            runCatching {
                windowManager.addView(canvasView, params)
                debugView = canvasView
            }
        } else if (!visible && debugView != null) {
            runCatching { windowManager.removeView(debugView) }
            debugView = null
        }
    }

    fun hide() {
        mainHandler.post {
            setDebugCanvasVisible(false)
            controlRoot?.let { runCatching { windowManager.removeView(it) } }
            controlRoot = null
            statusText = null
        }
    }

    private fun makePillButton(label: String, bgColor: Int, onClick: () -> Unit): Button {
        return Button(context).apply {
            text = label
            textSize = 10f
            setTextColor(Color.WHITE)
            isAllCaps = false
            minWidth = 0
            minimumWidth = 0
            minHeight = 0
            minimumHeight = 0
            setPadding(14, 8, 14, 8)
            background = GradientDrawable().apply {
                setColor(bgColor)
                cornerRadius = 12f
            }
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply {
                setMargins(4, 4, 4, 4)
            }
            setOnClickListener { onClick() }
        }
    }

    private class DebugCanvasView(
        context: Context,
        private var config: SkpConfig
    ) : View(context) {
        private var state = OverlayHudState()

        private val roiPaint = Paint().apply {
            color = Color.argb(170, 56, 189, 248)
            style = Paint.Style.STROKE
            strokeWidth = 2.5f
        }
        private val forbiddenPaint = Paint().apply {
            color = Color.argb(180, 239, 68, 68)
            style = Paint.Style.STROKE
            strokeWidth = 3.5f
        }
        private val joyPaint = Paint().apply {
            color = Color.argb(230, 34, 197, 94)
            style = Paint.Style.STROKE
            strokeWidth = 6f
        }
        private val lootPaint = Paint().apply {
            color = Color.argb(240, 250, 204, 21)
            style = Paint.Style.STROKE
            strokeWidth = 5f
        }

        fun updateConfig(newConfig: SkpConfig) {
            config = newConfig
            invalidate()
        }

        fun updateHudState(newState: OverlayHudState) {
            state = newState
            invalidate()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val w = width.toFloat()
            val h = height.toFloat()
            if (w <= 0f || h <= 0f) return

            // Draw key ROIs (HP, MP, Minimap)
            listOf(config.rois.hpBar, config.rois.mpBar, config.rois.minimap).forEach { r ->
                canvas.drawRect(RectF(r.left * w, r.top * h, r.right * w, r.bottom * h), roiPaint)
            }

            // Draw hard-blocked Gem Revive guard zones
            config.forbiddenRects.forEach { fr ->
                canvas.drawRect(RectF(fr.left * w, fr.top * h, fr.right * w, fr.bottom * h), forbiddenPaint)
            }

            // Draw joystick ring + active direction vector
            val jx = config.controls.joystick.x * w
            val jy = config.controls.joystick.y * h
            val jr = config.controls.joystick.radius * minOf(w, h)
            canvas.drawCircle(jx, jy, jr, roiPaint)
            if (state.joyDx != 0f || state.joyDy != 0f) {
                canvas.drawLine(jx, jy, jx + state.joyDx * jr, jy + state.joyDy * jr, joyPaint)
            }

            // Draw live minimap BFS corridor steering vector
            state.minimap?.let { mm ->
                if (mm.minimapVisible && (mm.dirX != 0f || mm.dirY != 0f)) {
                    val mRect = config.rois.minimap
                    val mcx = ((mRect.left + mRect.right) * 0.5f) * w
                    val mcy = ((mRect.top + mRect.bottom) * 0.5f) * h
                    canvas.drawLine(mcx, mcy, mcx + mm.dirX * 65f, mcy + mm.dirY * 65f, joyPaint)
                    canvas.drawLine(w * 0.5f, h * 0.5f, w * 0.5f + mm.dirX * 140f, h * 0.5f + mm.dirY * 140f, roiPaint)
                }
            }

            // Draw detected enemy target reticle
            state.enemy?.let { en ->
                if (en.hasLocalizedTarget) {
                    val ex = en.nearestNormX * w
                    val ey = en.nearestNormY * h
                    canvas.drawCircle(ex, ey, 34f, forbiddenPaint)
                    canvas.drawLine(w * 0.5f, h * 0.5f, ex, ey, forbiddenPaint)
                }
            }

            // Draw detected rare loot reticle
            state.loot?.let { lt ->
                val lx = lt.normX * w
                val ly = lt.normY * h
                canvas.drawCircle(lx, ly, 36f, lootPaint)
                canvas.drawLine(w * 0.5f, h * 0.5f, lx, ly, lootPaint)
            }
        }
    }
}
