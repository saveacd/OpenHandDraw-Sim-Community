package com.openhanddraw.sim.bridge

import android.util.Base64
import org.json.JSONObject
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL

/**
 * Authenticated HTTP client connecting Android Controller to the OpenHandDraw-Sim P9 Server.
 * Security invariant: Never embeds cloud LLM API keys; uses short-lived session Bearer tokens only.
 */
class ServerApiClient(
    private val baseUrl: String,
    private val sessionBearerToken: String
) {
    fun createDistillJob(
        artistId: String,
        styleTag: String,
        objectType: String,
        licenseConfirmed: Boolean,
        totalBytes: Long,
        expectedSha256: String,
        idempotencyKey: String
    ): JSONObject {
        val body = JSONObject().apply {
            put("job_kind", "distill")
            put("artist_id", artistId)
            put("style_tag", styleTag)
            put("object_type", objectType)
            put("license_confirmed", licenseConfirmed)
            put("distill_mode", "deep_knowledge")
            put("total_expected_bytes", totalBytes)
            put("expected_full_sha256", expectedSha256)
        }
        return requestJson("POST", "/api/v1/jobs/create", body, mapOf("Idempotency-Key" to idempotencyKey))
    }

    fun uploadAuthorizedMediaResumable(
        jobId: String,
        manifest: DistillationUploadManifest,
        payload: ByteArray
    ): Int {
        var uploadedChunks = 0
        for (chunk in manifest.chunks) {
            val start = chunk.offsetBytes.toInt()
            val slice = payload.copyOfRange(start, start + chunk.lengthBytes)
            val b64 = Base64.encodeToString(slice, Base64.NO_WRAP)
            val body = JSONObject().apply {
                put("file_role", manifest.fileName)
                put("chunk_index", chunk.chunkIndex)
                put("offset_bytes", chunk.offsetBytes)
                put("chunk_sha256", chunk.chunkSha256)
                put("data_base64", b64)
            }
            val resp = requestJson("PUT", "/api/v1/jobs/$jobId/upload_chunk", body)
            if (resp.optBoolean("chunk_sha256_verified", false)) {
                uploadedChunks += 1
            }
        }
        return uploadedChunks
    }

    fun triggerDistillation(jobId: String): JSONObject {
        return requestJson("POST", "/api/v1/jobs/$jobId/run_distill", JSONObject())
    }

    fun reportClientExecution(
        jobId: String,
        deviceId: String,
        completedActions: Int,
        status: String,
        notes: String = ""
    ): JSONObject {
        val body = JSONObject().apply {
            put("device_id", deviceId)
            put("completed_actions", completedActions)
            put("status", status)
            put("notes", notes)
        }
        return requestJson("POST", "/api/v1/jobs/$jobId/report", body)
    }

    private fun requestJson(
        method: String,
        path: String,
        jsonBody: JSONObject?,
        extraHeaders: Map<String, String> = emptyMap()
    ): JSONObject {
        val cleanBase = baseUrl.trimEnd('/')
        val conn = (URL("$cleanBase$path").openConnection() as HttpURLConnection).apply {
            requestMethod = method
            connectTimeout = 10000
            readTimeout = 30000
            setRequestProperty("Authorization", "Bearer $sessionBearerToken")
            setRequestProperty("Content-Type", "application/json; charset=utf-8")
            for ((k, v) in extraHeaders) {
                setRequestProperty(k, v)
            }
            if (jsonBody != null && (method == "POST" || method == "PUT")) {
                doOutput = true
                OutputStreamWriter(outputStream, Charsets.UTF_8).use { writer ->
                    writer.write(jsonBody.toString())
                }
            }
        }
        val code = conn.responseCode
        val stream = if (code in 200..299) conn.inputStream else conn.errorStream
        val text = stream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() } ?: "{}"
        if (code !in 200..299) {
            throw IllegalStateException("HTTP $code from $path: $text")
        }
        return JSONObject(text)
    }
}
