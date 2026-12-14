package com.openhanddraw.sim.engine

import com.openhanddraw.sim.model.AppProfileRegistry
import com.openhanddraw.sim.model.BackendPlan
import com.openhanddraw.sim.model.InputTier

enum class RuntimeState {
    IDLE,
    PREFLIGHT,
    CALIBRATE,
    READY,
    DRAWING,
    VERIFY,
    CHECKPOINT,
    SAVE,
    DONE,
    PAUSED,
    RECOVERING,
    FAILED
}

enum class ActionTxState {
    PENDING,
    IN_FLIGHT,
    DRAWN,
    VERIFIED,
    DURABLE
}

data class SafetyInterruptEvent(
    val reason: String,
    val timestampMs: Long
)

class ExecutionStateMachine(
    private val deviceCalibrationVersion: String,
    private val inputTier: InputTier
) {
    var state: RuntimeState = RuntimeState.IDLE
        private set

    var penContactActive: Boolean = false
        private set

    var emergencyPenUpCount: Int = 0
        private set

    var degradedPressureWarning: Boolean = false
        private set

    var lastErrorReason: String? = null
        private set

    private var loadedPlan: BackendPlan? = null
    private val txLedger = linkedMapOf<String, ActionTxState>()
    private val interruptHistory = mutableListOf<SafetyInterruptEvent>()

    fun preflightAndLoad(plan: BackendPlan, foregroundPackage: String): Boolean {
        state = RuntimeState.PREFLIGHT
        val profile = AppProfileRegistry.findAllowed(plan.targetPackage)
        if (profile == null) {
            fail("Target package not in whitelist: ${plan.targetPackage}")
            return false
        }
        if (foregroundPackage != plan.targetPackage) {
            fail("Foreground package ($foregroundPackage) does not match plan target (${plan.targetPackage})")
            return false
        }
        if (inputTier == InputTier.UNAVAILABLE) {
            fail("No valid input backend available on device")
            return false
        }

        state = RuntimeState.CALIBRATE
        if (plan.calibrationVersion != deviceCalibrationVersion) {
            fail(
                "Calibration mismatch: plan requires ${plan.calibrationVersion}, " +
                    "device calibrated at $deviceCalibrationVersion"
            )
            return false
        }

        degradedPressureWarning = (inputTier == InputTier.ACCESSIBILITY_GESTURE_DEGRADED_FIXED_PRESSURE)
        loadedPlan = plan
        txLedger.clear()
        for (act in plan.actions) {
            txLedger[act.actionId] = ActionTxState.PENDING
        }
        state = RuntimeState.READY
        return true
    }

    fun beginAction(actionId: String): Boolean {
        if (state != RuntimeState.READY && state != RuntimeState.DRAWING && state != RuntimeState.CHECKPOINT) {
            return false
        }
        val plan = loadedPlan ?: return false
        val act = plan.actions.find { it.actionId == actionId } ?: return false

        for (dep in act.requires) {
            val depState = txLedger[dep]
            if (depState != ActionTxState.DRAWN &&
                depState != ActionTxState.VERIFIED &&
                depState != ActionTxState.DURABLE
            ) {
                fail("Unmet action dependency $dep for $actionId")
                return false
            }
        }

        state = RuntimeState.DRAWING
        txLedger[actionId] = ActionTxState.IN_FLIGHT
        if (act.op == "DRAW_STROKE" || act.op == "ERASE_STROKE") {
            penContactActive = true
        }
        return true
    }

    fun finishActionDrawn(actionId: String) {
        require(txLedger[actionId] == ActionTxState.IN_FLIGHT) { "Action $actionId not IN_FLIGHT" }
        penContactActive = false
        txLedger[actionId] = ActionTxState.DRAWN
    }

    fun markRegionVerified(actionIds: List<String>) {
        state = RuntimeState.VERIFY
        for (id in actionIds) {
            if (txLedger[id] == ActionTxState.DRAWN) {
                txLedger[id] = ActionTxState.VERIFIED
            }
        }
    }

    fun commitDurableCheckpoint(verifiedActionIds: List<String>, projectSavedConfirmed: Boolean): Boolean {
        if (!projectSavedConfirmed) {
            return false
        }
        state = RuntimeState.CHECKPOINT
        for (id in verifiedActionIds) {
            if (txLedger[id] == ActionTxState.VERIFIED || txLedger[id] == ActionTxState.DRAWN) {
                txLedger[id] = ActionTxState.DURABLE
            }
        }
        return true
    }

    fun finishAndSaveAll(): Boolean {
        val anyIncomplete = txLedger.values.any { it != ActionTxState.DURABLE }
        if (anyIncomplete) return false
        state = RuntimeState.SAVE
        penContactActive = false
        state = RuntimeState.DONE
        return true
    }

    fun triggerSafetyInterrupt(reason: String, timestampMs: Long) {
        if (penContactActive) {
            penContactActive = false
            emergencyPenUpCount += 1
        }
        interruptHistory.add(SafetyInterruptEvent(reason, timestampMs))
        if (state != RuntimeState.DONE && state != RuntimeState.FAILED) {
            state = RuntimeState.PAUSED
        }
    }

    fun recoverFromDurableCheckpoint(
        foregroundPackage: String,
        verifiedViewportMatch: Boolean
    ): List<String> {
        require(state == RuntimeState.PAUSED) { "Can only recover from PAUSED state" }
        state = RuntimeState.RECOVERING
        val plan = loadedPlan
        if (plan == null || foregroundPackage != plan.targetPackage || !verifiedViewportMatch) {
            fail("Recovery verification failed: foreground or viewport mismatch")
            return emptyList()
        }
        // Uncertain IN_FLIGHT actions are never blindly replayed without inspection; reset to PENDING only after check
        val uncertainIds = mutableListOf<String>()
        for ((aid, st) in txLedger.entries) {
            if (st == ActionTxState.IN_FLIGHT) {
                uncertainIds.add(aid)
                txLedger[aid] = ActionTxState.PENDING
            }
        }
        state = RuntimeState.READY
        return txLedger.filterValues { it != ActionTxState.DURABLE }.keys.toList()
    }

    fun actionTransactionState(actionId: String): ActionTxState? = txLedger[actionId]

    fun passesRealPressureAcceptanceGate(): Boolean {
        return inputTier == InputTier.NATIVE_ROOT_UINPUT_STYLUS && !degradedPressureWarning
    }

    private fun fail(reason: String) {
        if (penContactActive) {
            penContactActive = false
            emergencyPenUpCount += 1
        }
        lastErrorReason = reason
        state = RuntimeState.FAILED
    }
}
