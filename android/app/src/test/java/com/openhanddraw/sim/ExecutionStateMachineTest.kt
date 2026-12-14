package com.openhanddraw.sim

import com.openhanddraw.sim.bridge.DistillationUploadPlanner
import com.openhanddraw.sim.engine.ActionTxState
import com.openhanddraw.sim.engine.ExecutionStateMachine
import com.openhanddraw.sim.engine.RuntimeState
import com.openhanddraw.sim.model.BackendPlan
import com.openhanddraw.sim.model.InputTier
import com.openhanddraw.sim.model.ViewportTransform
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ExecutionStateMachineTest {

    private val samplePlanJson = """
        {
          "schema_version": "1.0",
          "job_id": "job_android_test_001",
          "target_package": "jp.ne.ibis.ibispaintx.app",
          "calibration_version": "cal_ibis_v1.0",
          "canvas_width_px": 1024,
          "canvas_height_px": 571,
          "actions": [
            {
              "action_id": "A001",
              "op": "CREATE_LAYER",
              "layer": "sketch_guides",
              "requires": []
            },
            {
              "action_id": "A002",
              "op": "DRAW_STROKE",
              "object_id": "head_axis",
              "layer": "sketch_guides",
              "brush_ref": "pencil_2b",
              "points": [
                {"x": 512.0, "y": 100.0, "pressure": 0.25, "t_ms": 0},
                {"x": 512.0, "y": 400.0, "pressure": 0.40, "t_ms": 220}
              ],
              "requires": ["A001"]
            }
          ]
        }
    """.trimIndent()

    @Test
    fun testCalibrationLockAndHappyPathDurability() {
        val plan = BackendPlan.parseJson(samplePlanJson)
        val mismatchSm = ExecutionStateMachine("cal_ibis_OLD", InputTier.NATIVE_ROOT_UINPUT_STYLUS)
        assertFalse(mismatchSm.preflightAndLoad(plan, "jp.ne.ibis.ibispaintx.app"))
        assertEquals(RuntimeState.FAILED, mismatchSm.state)

        val sm = ExecutionStateMachine("cal_ibis_v1.0", InputTier.NATIVE_ROOT_UINPUT_STYLUS)
        assertTrue(sm.preflightAndLoad(plan, "jp.ne.ibis.ibispaintx.app"))
        assertEquals(RuntimeState.READY, sm.state)
        assertTrue(sm.passesRealPressureAcceptanceGate())

        assertTrue(sm.beginAction("A001"))
        sm.finishActionDrawn("A001")
        assertTrue(sm.beginAction("A002"))
        assertTrue(sm.penContactActive)
        sm.finishActionDrawn("A002")
        assertFalse(sm.penContactActive)

        sm.markRegionVerified(listOf("A001", "A002"))
        assertTrue(sm.commitDurableCheckpoint(listOf("A001", "A002"), projectSavedConfirmed = true))
        assertEquals(ActionTxState.DURABLE, sm.actionTransactionState("A002"))
        assertTrue(sm.finishAndSaveAll())
        assertEquals(RuntimeState.DONE, sm.state)
    }

    @Test
    fun testSafetyInterruptReleasesPenAndRecoversUncertainAction() {
        val plan = BackendPlan.parseJson(samplePlanJson)
        val sm = ExecutionStateMachine(
            "cal_ibis_v1.0",
            InputTier.ACCESSIBILITY_GESTURE_DEGRADED_FIXED_PRESSURE
        )
        assertTrue(sm.preflightAndLoad(plan, "jp.ne.ibis.ibispaintx.app"))
        assertFalse(sm.passesRealPressureAcceptanceGate())

        assertTrue(sm.beginAction("A001"))
        sm.finishActionDrawn("A001")
        sm.markRegionVerified(listOf("A001"))
        sm.commitDurableCheckpoint(listOf("A001"), projectSavedConfirmed = true)

        assertTrue(sm.beginAction("A002"))
        assertTrue(sm.penContactActive)

        // Simulate incoming call / foreground switch interrupt mid-stroke
        sm.triggerSafetyInterrupt("FOREGROUND_CHANGED", 1500L)
        assertFalse(sm.penContactActive)
        assertEquals(1, sm.emergencyPenUpCount)
        assertEquals(RuntimeState.PAUSED, sm.state)

        val remaining = sm.recoverFromDurableCheckpoint(
            foregroundPackage = "jp.ne.ibis.ibispaintx.app",
            verifiedViewportMatch = true
        )
        assertEquals(RuntimeState.READY, sm.state)
        assertEquals(listOf("A002"), remaining)
    }

    @Test
    fun testViewportCoordinateTransformAndDistillationChunking() {
        val vp = ViewportTransform(
            canvasWidth = 1000.0,
            canvasHeight = 600.0,
            scale = 1.0,
            rotationRad = 0.0,
            offsetXScreenPx = 600.0,
            offsetYScreenPx = 500.0,
            screenWidthPx = 1200,
            screenHeightPx = 1000,
            safeLeftPx = 50,
            safeTopPx = 80,
            safeRightPx = 1150,
            safeBottomPx = 920
        )
        val (sx, sy) = vp.canvasToScreen(500.0, 300.0)
        assertEquals(600.0, sx, 1e-6)
        assertEquals(500.0, sy, 1e-6)
        assertTrue(vp.isWithinSafeCanvasViewport(sx, sy))

        val payload = ByteArray(2500) { (it % 251).toByte() }
        val manifest = DistillationUploadPlanner.buildChunkedManifest(
            uploadId = "up_001",
            artistId = "artist_anon_01",
            styleTag = "anime_pencil",
            licenseConfirmed = true,
            mode = "deep_knowledge",
            fileName = "eye_demo.mp4",
            payload = payload,
            chunkSizeBytes = 1024
        )
        assertEquals(3, manifest.chunks.size)
        assertEquals(2500L, manifest.totalBytes)
    }
}
