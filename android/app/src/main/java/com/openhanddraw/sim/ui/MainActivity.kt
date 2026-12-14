package com.openhanddraw.sim.ui

import android.app.Activity
import android.os.Bundle
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.openhanddraw.sim.bridge.DistillationUploadPlanner
import com.openhanddraw.sim.bridge.ServerApiClient
import com.openhanddraw.sim.engine.ExecutionStateMachine
import com.openhanddraw.sim.model.AppProfileRegistry
import com.openhanddraw.sim.model.BackendPlan
import com.openhanddraw.sim.model.InputTier
import java.io.File

class MainActivity : Activity() {

    private lateinit var statusView: TextView
    private lateinit var serverUrlInput: EditText
    private lateinit var planPathInput: EditText
    private var stateMachine: ExecutionStateMachine? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val scroll = ScrollView(this)
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(40, 40, 40, 40)
        }

        val title = TextView(this).apply {
            text = "OpenHandDraw-Sim V1.1 (Android Controller & Distillation Console)"
            textSize = 18f
        }
        root.addView(title)

        serverUrlInput = EditText(this).apply {
            hint = "Server URL (e.g. http://10.0.2.2:8080)"
            setText("http://127.0.0.1:8080")
        }
        root.addView(serverUrlInput)

        planPathInput = EditText(this).apply {
            hint = "Local Backend Plan JSON path"
            setText(File(filesDir, "cached_plan.backend_plan.json").absolutePath)
        }
        root.addView(planPathInput)

        statusView = TextView(this).apply {
            text = buildInitialDiagnosticSummary()
            setPadding(0, 24, 0, 24)
        }
        root.addView(statusView)

        val btnDiagnose = Button(this).apply {
            text = "1. Run Device & Input Tier Diagnostics"
            setOnClickListener {
                statusView.text = runLocalDeviceProbe()
            }
        }
        root.addView(btnDiagnose)

        val btnImportPlan = Button(this).apply {
            text = "2. Load & Preflight Local Backend Plan"
            setOnClickListener {
                statusView.text = loadAndPreflightBackendPlan(planPathInput.text.toString().trim())
            }
        }
        root.addView(btnImportPlan)

        val btnDistillConsole = Button(this).apply {
            text = "3. Verify Chunked Upload & Server Distillation Link"
            setOnClickListener {
                Thread {
                    val msg = runDistillationConnectivityCheck(serverUrlInput.text.toString().trim())
                    runOnUiThread { statusView.text = msg }
                }.start()
            }
        }
        root.addView(btnDistillConsole)

        val btnEmergencyStop = Button(this).apply {
            text = "EMERGENCY PEN-UP & STOP"
            setOnClickListener {
                val sm = stateMachine
                if (sm != null) {
                    sm.triggerSafetyInterrupt("USER_EMERGENCY_STOP_BUTTON", System.currentTimeMillis())
                    statusView.text = "EMERGENCY PEN-UP EXECUTED: state=${sm.state}, penContact=${sm.penContactActive}, penUpCount=${sm.emergencyPenUpCount}"
                } else {
                    statusView.text = "EMERGENCY PEN-UP TRIGGERED: No active stateMachine session; stylus idle."
                }
            }
        }
        root.addView(btnEmergencyStop)

        scroll.addView(root)
        setContentView(scroll)
    }

    private fun detectInputTier(): InputTier {
        val helperBin = File("/data/local/tmp/ohd_uinput_helper")
        return if (helperBin.exists() && helperBin.canExecute()) {
            InputTier.NATIVE_ROOT_UINPUT_STYLUS
        } else {
            InputTier.ACCESSIBILITY_GESTURE_DEGRADED_FIXED_PRESSURE
        }
    }

    private fun loadAndPreflightBackendPlan(pathStr: String): String {
        val f = File(pathStr)
        if (!f.exists()) {
            return "Backend plan file not found at: $pathStr\nPlace an authorized .backend_plan.json bundle in app storage first."
        }
        return try {
            val rawJson = f.readText(Charsets.UTF_8)
            val plan = BackendPlan.fromJsonString(rawJson)
            val tier = detectInputTier()
            val sm = ExecutionStateMachine(
                deviceCalibrationVersion = plan.calibrationVersion,
                inputTier = tier
            )
            val ok = sm.preflightAndLoad(plan, foregroundPackage = plan.targetPackage)
            stateMachine = sm
            buildString {
                appendLine("=== Backend Plan Preflight Result ===")
                appendLine("Loaded Plan Job: ${plan.jobId} (${plan.actions.size} actions)")
                appendLine("Target Package: ${plan.targetPackage}")
                appendLine("Input Tier: $tier (degradedWarning=${sm.degradedPressureWarning})")
                appendLine("Preflight State: ${sm.state} (ok=$ok, err=${sm.lastErrorReason ?: "none"})")
            }
        } catch (e: Exception) {
            "Backend plan validation failed: ${e.message}"
        }
    }

    private fun runDistillationConnectivityCheck(serverUrl: String): String {
        return try {
            val sampleClipFile = File(filesDir, "authorized_clip.mp4")
            if (!sampleClipFile.exists()) {
                return "Local authorized_clip.mp4 not staged in ${filesDir.absolutePath}; ServerApiClient configured for $serverUrl (zero client LLM keys)."
            }
            val bytes = sampleClipFile.readBytes()
            val manifest = DistillationUploadPlanner.buildChunkedManifest(
                uploadId = "upl_${System.currentTimeMillis()}",
                artistId = "mobile_user",
                styleTag = "anime_pencil",
                licenseConfirmed = true,
                mode = "deep_knowledge",
                fileName = "teaching_clip.mp4",
                payload = bytes
            )
            val api = ServerApiClient(serverUrl, "ohd_local_dev_session_token")
            val created = api.createDistillJob(
                artistId = manifest.artistId,
                styleTag = manifest.styleTag,
                objectType = "eye",
                licenseConfirmed = true,
                totalBytes = manifest.totalBytes,
                expectedSha256 = manifest.fullFileSha256,
                idempotencyKey = manifest.uploadId
            )
            val jobId = created.getString("job_id")
            val count = api.uploadAuthorizedMediaResumable(jobId, manifest, bytes)
            val res = api.triggerDistillation(jobId)
            "Distillation Succeeded: jobId=$jobId, chunksVerified=$count, skills=${res.optJSONArray("extracted_skills")}"
        } catch (e: Exception) {
            "Server distillation request info: ${e.message}"
        }
    }

    private fun buildInitialDiagnosticSummary(): String {
        return buildString {
            appendLine("Automation Disclosure: Automated Brush Replication & Skill Distillation System")
            appendLine("Primary Target: ${AppProfileRegistry.IBIS_PAINT_X.displayName}")
            appendLine("Secondary Target: ${AppProfileRegistry.HUASHIJIE_PRO.displayName}")
            appendLine("State: IDLE (Awaiting calibration & user-authorized plan)")
        }
    }

    private fun runLocalDeviceProbe(): String {
        val dm = resources.displayMetrics
        val uinputFile = File("/dev/uinput")
        val tier = detectInputTier()
        return buildString {
            appendLine("=== Device Diagnostic Report ===")
            appendLine("Screen Px: ${dm.widthPixels} x ${dm.heightPixels} (density=${dm.density})")
            appendLine("/dev/uinput node visible to app UID: ${uinputFile.exists()}")
            appendLine("Detected Input Tier: $tier")
            appendLine("Root Helper Requirement: Restricted ohd_uinput_helper required for real stylus pressure.")
            appendLine("Fallback Policy: Accessibility gesture is fixed-pressure only (marked DEGRADED).")
        }
    }
}
