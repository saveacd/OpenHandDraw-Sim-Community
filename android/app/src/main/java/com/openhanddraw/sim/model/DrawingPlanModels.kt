package com.openhanddraw.sim.model

import org.json.JSONObject
import java.security.MessageDigest
import kotlin.math.cos
import kotlin.math.sin

enum class InputTier {
    NATIVE_ROOT_UINPUT_STYLUS,
    ACCESSIBILITY_GESTURE_DEGRADED_FIXED_PRESSURE,
    UNAVAILABLE
}

data class StrokePoint(
    val x: Double,
    val y: Double,
    val pressure: Double,
    val tMs: Long,
    val tiltXDeg: Double = 0.0,
    val tiltYDeg: Double = 0.0
)

data class PlanAction(
    val actionId: String,
    val op: String,
    val objectId: String?,
    val layer: String?,
    val brushRef: String?,
    val points: List<StrokePoint>,
    val requires: List<String>
)

data class BackendPlan(
    val schemaVersion: String,
    val jobId: String,
    val targetPackage: String,
    val calibrationVersion: String,
    val canvasWidthPx: Int,
    val canvasHeightPx: Int,
    val planSha256: String,
    val actions: List<PlanAction>
) {
    companion object {
        private val ALLOWED_OPS = setOf(
            "CREATE_CANVAS", "CREATE_LAYER", "SELECT_LAYER", "SET_LAYER_OPACITY",
            "SET_BLEND_MODE", "SET_BRUSH", "SET_SIZE", "SET_OPACITY", "SET_COLOR",
            "DRAW_STROKE", "DRAW_GROUP", "FILL_REGION", "SELECT_REGION",
            "CLEAR_SELECTION", "ERASE_STROKE", "SET_VIEWPORT", "VERIFY_REGION",
            "CHECKPOINT", "UNDO", "SAVE_PROJECT", "EXPORT_IMAGE"
        )

        fun sha256Hex(bytes: ByteArray): String {
            val md = MessageDigest.getInstance("SHA-256")
            return md.digest(bytes).joinToString("") { "%02x".format(it) }
        }

        fun parseJson(rawJson: String): BackendPlan {
            val root = JSONObject(rawJson)
            val schema = root.getString("schema_version")
            require(schema == "1.0") { "Unsupported schema_version: $schema" }
            val jobId = root.getString("job_id")
            val pkg = root.getString("target_package")
            val calVer = root.getString("calibration_version")
            val cw = root.getInt("canvas_width_px")
            val ch = root.getInt("canvas_height_px")
            require(cw > 0 && ch > 0) { "Invalid canvas dimensions: ${cw}x${ch}" }

            val actionsArr = root.getJSONArray("actions")
            val parsedActions = mutableListOf<PlanAction>()
            val seenIds = mutableSetOf<String>()

            for (i in 0 until actionsArr.length()) {
                val item = actionsArr.getJSONObject(i)
                val aid = item.getString("action_id")
                require(seenIds.add(aid)) { "Duplicate action_id: $aid" }
                val op = item.getString("op")
                require(op in ALLOWED_OPS) { "Unregistered Drawing Plan op: $op" }

                val pts = mutableListOf<StrokePoint>()
                if (item.has("points") && !item.isNull("points")) {
                    val parr = item.getJSONArray("points")
                    var prevT = -1L
                    for (j in 0 until parr.length()) {
                        val p = parr.getJSONObject(j)
                        val px = p.getDouble("x")
                        val py = p.getDouble("y")
                        val pr = p.getDouble("pressure")
                        val tm = p.getLong("t_ms")
                        require(px.isFinite() && py.isFinite() && pr in 0.0..1.0) {
                            "Invalid point value in action $aid"
                        }
                        require(tm >= prevT && tm >= 0L) {
                            "Non-monotonic timestamp in action $aid"
                        }
                        prevT = tm
                        pts.add(
                            StrokePoint(
                                x = px,
                                y = py,
                                pressure = pr,
                                tMs = tm,
                                tiltXDeg = p.optDouble("tilt_x_deg", 0.0),
                                tiltYDeg = p.optDouble("tilt_y_deg", 0.0)
                            )
                        )
                    }
                }

                val reqs = mutableListOf<String>()
                if (item.has("requires") && !item.isNull("requires")) {
                    val rarr = item.getJSONArray("requires")
                    for (k in 0 until rarr.length()) {
                        reqs.add(rarr.getString(k))
                    }
                }

                parsedActions.add(
                    PlanAction(
                        actionId = aid,
                        op = op,
                        objectId = if (item.has("object_id") && !item.isNull("object_id")) item.getString("object_id") else null,
                        layer = if (item.has("layer") && !item.isNull("layer")) item.getString("layer") else null,
                        brushRef = if (item.has("brush_ref") && !item.isNull("brush_ref")) item.getString("brush_ref") else null,
                        points = pts,
                        requires = reqs
                    )
                )
            }

            return BackendPlan(
                schemaVersion = schema,
                jobId = jobId,
                targetPackage = pkg,
                calibrationVersion = calVer,
                canvasWidthPx = cw,
                canvasHeightPx = ch,
                planSha256 = sha256Hex(rawJson.toByteArray(Charsets.UTF_8)),
                actions = parsedActions
            )
        }
    }
}

data class ViewportTransform(
    val canvasWidth: Double,
    val canvasHeight: Double,
    val scale: Double,
    val rotationRad: Double,
    val offsetXScreenPx: Double,
    val offsetYScreenPx: Double,
    val screenWidthPx: Int,
    val screenHeightPx: Int,
    val safeLeftPx: Int,
    val safeTopPx: Int,
    val safeRightPx: Int,
    val safeBottomPx: Int
) {
    fun canvasToScreen(cx: Double, cy: Double): Pair<Double, Double> {
        val dx = cx - canvasWidth * 0.5
        val dy = cy - canvasHeight * 0.5
        val rx = (dx * cos(rotationRad) - dy * sin(rotationRad)) * scale
        val ry = (dx * sin(rotationRad) + dy * cos(rotationRad)) * scale
        val sx = offsetXScreenPx + rx
        val sy = offsetYScreenPx + ry
        return Pair(sx, sy)
    }

    fun isWithinSafeCanvasViewport(sx: Double, sy: Double): Boolean {
        return sx >= safeLeftPx && sx <= safeRightPx && sy >= safeTopPx && sy <= safeBottomPx
    }

    fun screenToNormalizedDevice(sx: Double, sy: Double): Pair<Double, Double> {
        require(screenWidthPx > 1 && screenHeightPx > 1) { "Invalid screen size" }
        val nx = (sx / (screenWidthPx - 1).toDouble()).coerceIn(0.0, 1.0)
        val ny = (sy / (screenHeightPx - 1).toDouble()).coerceIn(0.0, 1.0)
        return Pair(nx, ny)
    }
}

data class AppProfile(
    val packageName: String,
    val displayName: String,
    val testedVersionPrefix: String,
    val supportsStylusPressure: Boolean,
    val saveMenuStrategy: String,
    val supportStatus: String
)

object AppProfileRegistry {
    val IBIS_PAINT_X = AppProfile(
        packageName = "jp.ne.ibis.ibispaintx.app",
        displayName = "ibisPaint X (爱笔思画 X)",
        testedVersionPrefix = "12.",
        supportsStylusPressure = true,
        saveMenuStrategy = "back_to_my_gallery_and_export_png",
        supportStatus = "PRIMARY_TARGET_PROFILE_DEFINED_AWAITING_PHYSICAL_DEVICE"
    )

    val HUASHIJIE_PRO = AppProfile(
        packageName = "net.huanci.hsjpro",
        displayName = "Huashijie Pro (画世界 Pro)",
        testedVersionPrefix = "2.",
        supportsStylusPressure = true,
        saveMenuStrategy = "top_menu_export_psd_png",
        supportStatus = "SECONDARY_TARGET_MATRIX_DEFINED_AWAITING_PHYSICAL_DEVICE"
    )

    private val ALL = mapOf(
        IBIS_PAINT_X.packageName to IBIS_PAINT_X,
        HUASHIJIE_PRO.packageName to HUASHIJIE_PRO
    )

    fun findAllowed(packageName: String): AppProfile? = ALL[packageName]
}
