package com.skpai.local.ui

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.Settings
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.skpai.local.config.SkpConfig
import com.skpai.local.config.SkpConfigRepository
import rikka.shizuku.Shizuku

class MainActivity : AppCompatActivity() {

    private lateinit var statusText: TextView
    private lateinit var config: SkpConfig

    private val shizukuBinderReceivedListener = Shizuku.OnBinderReceivedListener {
        runOnUiThread { refreshStatus() }
    }

    private val shizukuBinderDeadListener = Shizuku.OnBinderDeadListener {
        runOnUiThread { refreshStatus() }
    }

    private val shizukuPermissionListener = Shizuku.OnRequestPermissionResultListener { _, grantResult ->
        val msg = if (grantResult == PackageManager.PERMISSION_GRANTED) {
            "Shizuku đã được cấp quyền!"
        } else {
            "Shizuku bị từ chối quyền."
        }
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
        refreshStatus()
    }

    private val mediaProjectionLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        if (result.resultCode == Activity.RESULT_OK && result.data != null) {
            val svcIntent = Intent(this, SkpBotForegroundService::class.java).apply {
                putExtra(SkpBotForegroundService.EXTRA_RESULT_CODE, result.resultCode)
                putExtra(SkpBotForegroundService.EXTRA_RESULT_DATA, result.data)
            }
            ContextCompat.startForegroundService(this, svcIntent)
            Toast.makeText(this, "Đã bật SKP-AI Overlay! Hãy mở Soul Knight Prequel.", Toast.LENGTH_LONG).show()
        } else {
            Toast.makeText(this, "Cần cấp quyền chụp màn hình MediaProjection.", Toast.LENGTH_SHORT).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        config = SkpConfigRepository.loadOrCreate(this)

        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(40, 64, 40, 48)
            setBackgroundColor(Color.parseColor("#0F172A"))
        }

        val title = TextView(this).apply {
            text = "SKP Local AI — Redmi K30 Pro"
            textSize = 20f
            setTextColor(Color.WHITE)
            setPadding(0, 0, 0, 16)
        }
        container.addView(title)

        statusText = TextView(this).apply {
            textSize = 13f
            setTextColor(Color.parseColor("#CBD5E1"))
            setPadding(0, 0, 0, 28)
        }
        container.addView(statusText)

        container.addView(makeActionButton("1. Cấp quyền Shizuku (Đa điểm & Độ sáng)") {
            requestShizukuPermission()
        })
        container.addView(makeActionButton("2. Cấp quyền Nút nổi (Overlay)") {
            if (!Settings.canDrawOverlays(this)) {
                startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName")))
            } else {
                Toast.makeText(this, "Overlay đã sẵn sàng.", Toast.LENGTH_SHORT).show()
            }
        })
        container.addView(makeActionButton("3. Cấp quyền Bộ nhớ (SKP_AI / Models)") {
            requestStorageAndNotification()
        })
        container.addView(makeActionButton("4. Khởi động Overlay & AI Engine") {
            startBotServiceFlow()
        })
        container.addView(makeActionButton("5. Mở Soul Knight Prequel (VN)") {
            val launch = packageManager.getLaunchIntentForPackage(config.targetPackage)
            if (launch != null) {
                startActivity(launch)
            } else {
                Toast.makeText(this, "Không tìm thấy gói ${config.targetPackage}", Toast.LENGTH_SHORT).show()
            }
        })

        val scroll = ScrollView(this).apply {
            setBackgroundColor(Color.parseColor("#0F172A"))
            addView(container)
        }
        setContentView(scroll)

        // Register Shizuku listeners AFTER config & statusText are fully initialized
        Shizuku.addBinderReceivedListenerSticky(shizukuBinderReceivedListener)
        Shizuku.addBinderDeadListener(shizukuBinderDeadListener)
        Shizuku.addRequestPermissionResultListener(shizukuPermissionListener)
        refreshStatus()
    }

    override fun onResume() {
        super.onResume()
        config = SkpConfigRepository.loadOrCreate(this)
        refreshStatus()
    }

    override fun onDestroy() {
        Shizuku.removeBinderReceivedListener(shizukuBinderReceivedListener)
        Shizuku.removeBinderDeadListener(shizukuBinderDeadListener)
        Shizuku.removeRequestPermissionResultListener(shizukuPermissionListener)
        super.onDestroy()
    }

    private fun makeActionButton(label: String, onClick: () -> Unit): Button {
        return Button(this).apply {
            text = label
            isAllCaps = false
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.parseColor("#1E293B"))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply {
                setMargins(0, 12, 0, 12)
            }
            setOnClickListener { onClick() }
        }
    }

    private fun requestShizukuPermission() {
        if (!runCatching { Shizuku.pingBinder() }.getOrDefault(false)) {
            Toast.makeText(this, "Hãy bật dịch vụ Shizuku trước!", Toast.LENGTH_LONG).show()
            return
        }
        if (Shizuku.checkSelfPermission() == PackageManager.PERMISSION_GRANTED) {
            Toast.makeText(this, "Shizuku đã được cấp quyền.", Toast.LENGTH_SHORT).show()
        } else {
            Shizuku.requestPermission(1001)
        }
    }

    private fun requestStorageAndNotification() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 1002)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && !Environment.isExternalStorageManager()) {
            val intent = Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION).apply {
                data = Uri.parse("package:$packageName")
            }
            startActivity(intent)
        } else {
            SkpConfigRepository.ensureDirectories(config.externalBaseDir)
            Toast.makeText(this, "Bộ nhớ SKP_AI đã sẵn sàng.", Toast.LENGTH_SHORT).show()
        }
    }

    private fun startBotServiceFlow() {
        if (!Settings.canDrawOverlays(this)) {
            Toast.makeText(this, "Vui lòng cấp quyền Overlay ở bước 2 trước.", Toast.LENGTH_SHORT).show()
            return
        }
        val mgr = getSystemService(MediaProjectionManager::class.java)
        mediaProjectionLauncher.launch(mgr.createScreenCaptureIntent())
    }

    private fun refreshStatus() {
        if (!::config.isInitialized || !::statusText.isInitialized) return
        val shizukuAlive = runCatching { Shizuku.pingBinder() }.getOrDefault(false)
        val shizukuGranted = shizukuAlive && runCatching {
            Shizuku.checkSelfPermission() == PackageManager.PERMISSION_GRANTED
        }.getOrDefault(false)
        val overlayOk = Settings.canDrawOverlays(this)
        val storageOk = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            Environment.isExternalStorageManager()
        } else {
            true
        }
        val modelExists = config.modelFile().exists()

        statusText.text = buildString {
            append("• Gói game: ").append(config.targetPackage).append("\n")
            append("• Shizuku: ").append(if (shizukuGranted) "OK" else if (shizukuAlive) "Chưa cấp quyền" else "Chưa chạy").append("\n")
            append("• Overlay: ").append(if (overlayOk) "OK" else "Chưa cấp").append("\n")
            append("• Bộ nhớ ngoài: ").append(if (storageOk) "OK" else "Chưa cấp").append("\n")
            append("• Model (.tflite): ").append(if (modelExists) "Đã tìm thấy" else "Chưa có (ghi REC + train Colab trước)").append("\n")
            append("• Thư mục nóng: ").append(config.externalBaseDir).append("\n")
            append("• Phím tắt: VolDown = Dừng khẩn cấp | VolUp = DAgger Takeover")
        }
    }
}
