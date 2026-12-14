package com.openhanddraw.sim.bridge

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Path
import android.view.accessibility.AccessibilityEvent
import com.openhanddraw.sim.model.AppProfileRegistry
import com.openhanddraw.sim.model.StrokePoint
import com.openhanddraw.sim.model.ViewportTransform

class OhdAccessibilityService : AccessibilityService() {

    @Volatile
    var currentForegroundPackage: String = ""
        private set

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        val pkg = event?.packageName?.toString() ?: return
        currentForegroundPackage = pkg
    }

    override fun onInterrupt() {
        // Android dispatches interrupt when accessibility feedback is preempted
    }

    /**
     * Degraded fallback path (Spec Section 9.3 Tier 3):
     * Standard Android Accessibility GestureDescription does NOT transmit per-sample stylus pressure.
     * Any execution using this path MUST set InputTier.ACCESSIBILITY_GESTURE_DEGRADED_FIXED_PRESSURE
     * and CANNOT be counted as passing real pressure acceptance.
     */
    fun dispatchDegradedFixedPressureStroke(
        targetPackage: String,
        points: List<StrokePoint>,
        viewport: ViewportTransform
    ): Boolean {
        if (AppProfileRegistry.findAllowed(targetPackage) == null) return false
        if (currentForegroundPackage != targetPackage) return false
        if (points.size < 2) return false

        val path = Path()
        for ((idx, pt) in points.withIndex()) {
            val (sx, sy) = viewport.canvasToScreen(pt.x, pt.y)
            if (!viewport.isWithinSafeCanvasViewport(sx, sy)) {
                return false
            }
            if (idx == 0) {
                path.moveTo(sx.toFloat(), sy.toFloat())
            } else {
                path.lineTo(sx.toFloat(), sy.toFloat())
            }
        }
        val durationMs = (points.last().tMs - points.first().tMs).coerceIn(16L, 15000L)
        val strokeDesc = GestureDescription.StrokeDescription(path, 0L, durationMs)
        val gesture = GestureDescription.Builder().addStroke(strokeDesc).build()
        return dispatchGesture(gesture, null, null)
    }
}
