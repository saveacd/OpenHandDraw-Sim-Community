package com.openhanddraw.sim.bridge

import com.openhanddraw.sim.model.BackendPlan
import org.json.JSONArray
import org.json.JSONObject

data class UploadChunkDescriptor(
    val chunkIndex: Int,
    val offsetBytes: Long,
    val lengthBytes: Int,
    val chunkSha256: String
)

data class DistillationUploadManifest(
    val uploadId: String,
    val artistId: String,
    val styleTag: String,
    val licenseConfirmed: Boolean,
    val mode: String,
    val fileName: String,
    val totalBytes: Long,
    val fullFileSha256: String,
    val chunks: List<UploadChunkDescriptor>
) {
    fun toJsonString(): String {
        val obj = JSONObject()
        obj.put("upload_id", uploadId)
        obj.put("artist_id", artistId)
        obj.put("style_tag", styleTag)
        obj.put("license_confirmed", licenseConfirmed)
        obj.put("mode", mode)
        obj.put("file_name", fileName)
        obj.put("total_bytes", totalBytes)
        obj.put("full_file_sha256", fullFileSha256)
        val arr = JSONArray()
        for (c in chunks) {
            val co = JSONObject()
            co.put("chunk_index", c.chunkIndex)
            co.put("offset_bytes", c.offsetBytes)
            co.put("length_bytes", c.lengthBytes)
            co.put("chunk_sha256", c.chunkSha256)
            arr.put(co)
        }
        obj.put("chunks", arr)
        return obj.toString()
    }
}

object DistillationUploadPlanner {
    private val ALLOWED_MODES = setOf("fast_stats", "deep_knowledge", "motor_dynamics")

    fun buildChunkedManifest(
        uploadId: String,
        artistId: String,
        styleTag: String,
        licenseConfirmed: Boolean,
        mode: String,
        fileName: String,
        payload: ByteArray,
        chunkSizeBytes: Int = 1024 * 1024
    ): DistillationUploadManifest {
        require(licenseConfirmed) { "User must explicitly confirm authorization/license before uploading media." }
        require(mode in ALLOWED_MODES) { "Unsupported distillation mode: $mode" }
        require(chunkSizeBytes > 0) { "chunkSizeBytes must be positive" }

        val fullSha = BackendPlan.sha256Hex(payload)
        val chunks = mutableListOf<UploadChunkDescriptor>()
        var offset = 0
        var idx = 0
        while (offset < payload.size) {
            val end = minOf(offset + chunkSizeBytes, payload.size)
            val slice = payload.copyOfRange(offset, end)
            chunks.add(
                UploadChunkDescriptor(
                    chunkIndex = idx,
                    offsetBytes = offset.toLong(),
                    lengthBytes = slice.size,
                    chunkSha256 = BackendPlan.sha256Hex(slice)
                )
            )
            offset = end
            idx += 1
        }

        return DistillationUploadManifest(
            uploadId = uploadId,
            artistId = artistId,
            styleTag = styleTag,
            licenseConfirmed = true,
            mode = mode,
            fileName = fileName,
            totalBytes = payload.size.toLong(),
            fullFileSha256 = fullSha,
            chunks = chunks
        )
    }
}
