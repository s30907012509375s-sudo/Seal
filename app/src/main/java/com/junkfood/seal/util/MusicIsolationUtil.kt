package com.junkfood.seal.util

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import java.io.File
import java.io.RandomAccessFile
import java.nio.FloatBuffer
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin
import okhttp3.OkHttpClient
import okhttp3.Request

/**
 * On-device music isolation (speech/vocals only) using the UVR MDX-Net model
 * (UVR_MDXNET_1_9703) running locally via ONNX Runtime.
 *
 * The model (~29.7 MB) is downloaded once on first use and cached in internal storage, so the
 * APK itself stays small and no audio ever leaves the device. Processing is fully local: the
 * downloaded file's audio is extracted with the bundled FFmpeg, separated chunk by chunk, and
 * muxed back next to the original file with a "_voice" suffix. The original download is always
 * kept; any failure leaves it untouched.
 */
object MusicIsolationUtil {
    private const val TAG = "MusicIsolation"

    /** Human-readable reason for the most recent isolation failure, for diagnostics. */
    @Volatile var lastError: String? = null
        private set

    private const val MODEL_NAME = "UVR_MDXNET_1_9703.onnx"
    private const val MODEL_URL =
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/$MODEL_NAME"
    private const val MODEL_SIZE = 29_704_740L

    // MDX-Net parameters (from the model metadata)
    private const val SAMPLE_RATE = 44100
    private const val N_FFT = 4096
    private const val HOP = 1024
    private const val DIM_F = 2048
    private const val DIM_T = 256
    private const val CHUNK = HOP * (DIM_T - 1) // 261120 samples per chunk
    private const val OVERLAP = CHUNK / 4
    private const val STEP = CHUNK - OVERLAP

    private val window =
        FloatArray(N_FFT) { i -> (0.5 - 0.5 * cos(2.0 * PI * i / N_FFT)).toFloat() }

    /**
     * Produces a speech-only copy of [inputPath] next to the original file.
     *
     * @param onProgress progress percentage 0..100 and a short stage label
     * @return path of the isolated file, or null on failure (original is kept either way)
     */
    fun isolateMusic(
        context: Context,
        inputPath: String,
        onProgress: (Int, String) -> Unit,
    ): String? {
        lastError = null
        val input = File(inputPath)
        if (!input.exists()) {
            lastError = "Downloaded file not found: $inputPath"
            writeDiagnosticLog(context, input, lastError!!)
            return null
        }
        val workDir = File(context.cacheDir, "music_isolation").apply { mkdirs() }
        val wavIn = File(workDir, "input.wav")
        val wavOut = File(workDir, "vocals.wav")
        return try {
            val ffmpeg = findFfmpeg(context) ?: error("FFmpeg binary not found")
            val model = ensureModel(context, onProgress)
            onProgress(12, "Extracting audio")
            runProcess(
                listOf(
                    ffmpeg.absolutePath,
                    "-y",
                    "-i",
                    input.absolutePath,
                    "-vn",
                    "-ac",
                    "2",
                    "-ar",
                    SAMPLE_RATE.toString(),
                    "-c:a",
                    "pcm_s16le",
                    wavIn.absolutePath,
                ),
                context,
            )
            separate(model, wavIn, wavOut) { p ->
                onProgress(15 + (p * 0.75f).toInt(), "Isolating music")
            }
            onProgress(92, "Saving voice-only file")
            val output = outputFileFor(input)
            // Mux into cache first: writing directly next to the download can
            // fail under scoped storage even when the download itself worked.
            val muxed = File(workDir, "voice_output.${output.extension}")
            val videoExts = setOf("mp4", "mkv", "webm", "mov", "avi", "m4v", "3gp", "ts")
            val isVideo = input.extension.lowercase() in videoExts
            val command =
                if (isVideo) {
                    listOf(
                        ffmpeg.absolutePath,
                        "-y",
                        "-i",
                        input.absolutePath,
                        "-i",
                        wavOut.absolutePath,
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0",
                        "-c:v",
                        "copy",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "160k",
                        "-shortest",
                        muxed.absolutePath,
                    )
                } else {
                    listOf(
                        ffmpeg.absolutePath,
                        "-y",
                        "-i",
                        wavOut.absolutePath,
                        "-c:a",
                        "aac",
                        "-b:a",
                        "160k",
                        muxed.absolutePath,
                    )
                }
            runProcess(command, context)
            if (!muxed.exists() || muxed.length() == 0L) error("Output file was not created")
            val saved = copyToDestination(context, muxed, output)
            onProgress(100, "Music isolation finished")
            saved.absolutePath
        } catch (e: Throwable) {
            Log.e(TAG, "Music isolation failed", e)
            lastError = "${e.javaClass.simpleName}: ${e.message ?: "unknown error"}"
            writeDiagnosticLog(context, input, lastError!!, e)
            null
        } finally {
            wavIn.delete()
            wavOut.delete()
        }
    }

    private fun outputFileFor(input: File): File {
        val ext =
            when (input.extension.lowercase()) {
                "webm" -> "mkv"
                "mp4", "mkv", "mov", "m4v" -> input.extension.lowercase()
                "avi", "3gp", "ts" -> "mp4"
                else -> "m4a"
            }
        var candidate = File(input.parentFile, "${input.nameWithoutExtension}_voice.$ext")
        var index = 1
        while (candidate.exists()) {
            candidate = File(input.parentFile, "${input.nameWithoutExtension}_voice ($index).$ext")
            index++
        }
        return candidate
    }

    private fun ensureModel(context: Context, onProgress: (Int, String) -> Unit): File {
        val dir = File(context.filesDir, "models").apply { mkdirs() }
        val model = File(dir, MODEL_NAME)
        if (model.exists() && model.length() == MODEL_SIZE) return model
        onProgress(2, "Downloading isolation model (one time, ~30 MB)")
        val tmp = File(dir, "$MODEL_NAME.part")
        val client = OkHttpClient()
        var lastFailure: Exception? = null
        for (attempt in 1..3) {
            try {
                val alreadyHave = if (tmp.exists()) tmp.length() else 0L
                val request =
                    Request.Builder().url(MODEL_URL).apply {
                        if (alreadyHave in 1 until MODEL_SIZE) {
                            header("Range", "bytes=$alreadyHave-")
                        }
                    }.build()
                client.newCall(request).execute().use { response ->
                    if (!response.isSuccessful) {
                        error("Model download failed: HTTP ${response.code}")
                    }
                    val body = response.body ?: error("Model download failed: empty response")
                    val resume = response.code == 206 && alreadyHave > 0
                    var downloaded = if (resume) alreadyHave else 0L
                    body.byteStream().use { input ->
                        java.io.FileOutputStream(tmp, resume).use { output ->
                            val buffer = ByteArray(64 * 1024)
                            while (true) {
                                val read = input.read(buffer)
                                if (read < 0) break
                                output.write(buffer, 0, read)
                                downloaded += read
                                onProgress(
                                    2 + (downloaded * 9 / MODEL_SIZE).toInt().coerceIn(0, 9),
                                    "Downloading isolation model (one time, ~30 MB)",
                                )
                            }
                        }
                    }
                }
                if (tmp.length() == MODEL_SIZE) break
                lastFailure =
                    IllegalStateException(
                        "Model download incomplete: ${tmp.length()}/$MODEL_SIZE bytes"
                    )
            } catch (e: Exception) {
                lastFailure = e
                Log.w(TAG, "Model download attempt $attempt failed", e)
            }
            if (attempt == 3) throw lastFailure ?: IllegalStateException("Model download failed")
        }
        if (tmp.length() != MODEL_SIZE) {
            error("Model download incomplete: ${tmp.length()}/$MODEL_SIZE bytes")
        }
        if (model.exists()) model.delete()
        check(tmp.renameTo(model)) { "Could not save isolation model" }
        return model
    }

    private fun copyToDestination(context: Context, muxed: File, output: File): File {
        try {
            output.parentFile?.mkdirs()
            muxed.inputStream().use { input ->
                output.outputStream().use { input.copyTo(it) }
            }
            if (output.exists() && output.length() > 0) return output
        } catch (e: Exception) {
            Log.w(TAG, "Could not write next to download, using app folder", e)
        }
        // Scoped-storage fallback: app-specific external folder (no permission needed).
        val fallbackDir =
            File(context.getExternalFilesDir(null) ?: context.filesDir, "Jeal").apply { mkdirs() }
        var fallback = File(fallbackDir, output.name)
        var index = 1
        while (fallback.exists()) {
            fallback = File(fallbackDir, "${output.nameWithoutExtension} ($index).${output.extension}")
            index++
        }
        muxed.inputStream().use { input ->
            fallback.outputStream().use { input.copyTo(it) }
        }
        check(fallback.exists() && fallback.length() > 0) { "Could not save voice-only file" }
        return fallback
    }

    private fun writeDiagnosticLog(
        context: Context,
        input: File,
        reason: String,
        cause: Throwable? = null,
    ) {
        val text = buildString {
            appendLine("Jeal music isolation failure")
            appendLine("Time: ${java.util.Date()}")
            appendLine("Input: ${input.absolutePath} (exists=${input.exists()}, size=${input.length()})")
            appendLine("Reason: $reason")
            appendLine("Android: ${android.os.Build.VERSION.RELEASE} (API ${android.os.Build.VERSION.SDK_INT})")
            appendLine("Device: ${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}")
            appendLine("ABIs: ${android.os.Build.SUPPORTED_ABIS.joinToString()}")
            cause?.let { appendLine(it.stackTraceToString()) }
        }
        // Next to the download if writable, otherwise app folder; both screenshot-able.
        val targets =
            listOfNotNull(
                input.parentFile?.let { File(it, "jeal_isolation_log.txt") },
                File(context.getExternalFilesDir(null) ?: context.filesDir, "jeal_isolation_log.txt"),
            )
        for (target in targets) {
            try {
                target.writeText(text)
                return
            } catch (e: Exception) {
                Log.w(TAG, "Could not write diagnostic log to $target", e)
            }
        }
    }

    private fun findFfmpeg(context: Context): File? {
        // youtubedl-android ships FFmpeg as a native executable named
        // libffmpeg.so in the app's native library dir, and/or extracted
        // under noBackupFilesDir/youtubedl-android. Search both, then verify
        // the candidate actually runs (it may need LD_LIBRARY_PATH for its
        // bundled shared libraries).
        val candidates = linkedSetOf<File>()
        val nativeDir = context.applicationInfo.nativeLibraryDir?.let { File(it) }
        if (nativeDir != null) {
            candidates += File(nativeDir, "libffmpeg.so")
            candidates += File(nativeDir, "ffmpeg")
        }
        val roots =
            listOfNotNull(
                File(context.noBackupFilesDir, "youtubedl-android"),
                context.noBackupFilesDir,
                context.filesDir,
            )
        for (root in roots) {
            if (!root.exists()) continue
            root.walkTopDown().maxDepth(6).forEach {
                if (it.isFile && (it.name == "ffmpeg" || it.name == "libffmpeg.so")) {
                    candidates += it
                }
            }
        }
        for (candidate in candidates) {
            if (!candidate.exists()) continue
            try {
                candidate.setExecutable(true, false)
            } catch (e: Exception) {
                // native lib dir files are already executable
            }
            try {
                runProcess(listOf(candidate.absolutePath, "-version"), context)
                Log.d(TAG, "Using FFmpeg at ${candidate.absolutePath}")
                return candidate
            } catch (e: Exception) {
                Log.w(TAG, "FFmpeg candidate not runnable: ${candidate.absolutePath}", e)
            }
        }
        return null
    }

    private fun runProcess(command: List<String>, context: Context? = null) {
        val builder = ProcessBuilder(command).redirectErrorStream(true)
        if (context != null) {
            val libPaths =
                listOfNotNull(
                    File(command.first()).parent,
                    context.applicationInfo.nativeLibraryDir,
                    File(context.noBackupFilesDir, "youtubedl-android").absolutePath,
                    File(context.noBackupFilesDir, "youtubedl-android/ffmpeg").absolutePath,
                    File(context.noBackupFilesDir, "youtubedl-android/ffmpeg/lib").absolutePath,
                ).joinToString(":")
            builder.environment()["LD_LIBRARY_PATH"] = libPaths
        }
        val process = builder.start()
        val output = process.inputStream.bufferedReader().readText()
        val code = process.waitFor()
        if (code != 0) {
            error("Command failed ($code): ${command.first()} ... ${output.takeLast(500)}")
        }
    }

    /** Runs MDX-Net separation from a 44.1kHz stereo WAV to a vocals WAV, streaming in chunks. */
    private fun separate(
        model: File,
        wavIn: File,
        wavOut: File,
        onProgress: (Int) -> Unit,
    ) {
        val reader = WavReader(wavIn)
        val totalSamples = reader.totalSamples
        val writer = WavWriter(wavOut, totalSamples)
        val env = OrtEnvironment.getEnvironment()
        val sessionOptions =
            OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 6))
            }
        env.createSession(model.absolutePath, sessionOptions).use { session ->
            val inputBuffer = FloatArray(4 * DIM_F * DIM_T)
            var carry = FloatArray(2 * OVERLAP)
            var carryWeight = FloatArray(OVERLAP)
            var pos = 0L
            var first = true
            while (pos < totalSamples) {
                val isLast = pos + CHUNK >= totalSamples
                val segment = reader.readStereo(pos, CHUNK) // [2][CHUNK], zero padded
                fillModelInput(segment, inputBuffer)
                val shape = longArrayOf(1, 4, DIM_F.toLong(), DIM_T.toLong())
                val output =
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(inputBuffer), shape).use { tensor
                        ->
                        session.run(mapOf("input" to tensor)).use { result ->
                            @Suppress("UNCHECKED_CAST")
                            val array = result[0].value as Array<Array<Array<FloatArray>>>
                            array[0]
                        }
                    }
                val vocals = inverseStft(output) // [2][CHUNK]
                // Cross-fade overlap with the previous chunk's tail.
                for (ch in 0..1) {
                    for (i in 0 until OVERLAP) {
                        val fadeIn = if (first) 1f else i.toFloat() / OVERLAP
                        val fadeOut = if (isLast) 1f else 1f - i.toFloat() / OVERLAP
                        val idx = CHUNK - OVERLAP + i
                        vocals[ch][idx] *= fadeOut
                        if (!first) {
                            vocals[ch][i] = vocals[ch][i] * fadeIn + carry[ch * OVERLAP + i]
                        }
                    }
                }
                val emit = min(STEP.toLong(), totalSamples - pos).toInt()
                writer.writeStereo(vocals, emit)
                if (!isLast) {
                    val newCarry = FloatArray(2 * OVERLAP)
                    for (ch in 0..1) {
                        System.arraycopy(vocals[ch], STEP, newCarry, ch * OVERLAP, OVERLAP)
                    }
                    carry = newCarry
                    carryWeight = FloatArray(OVERLAP)
                }
                first = false
                pos += STEP
                onProgress(((pos * 100) / totalSamples.coerceAtLeast(1)).toInt().coerceIn(0, 100))
            }
        }
        writer.close()
        reader.close()
    }

    /** STFT of a stereo chunk into the model input layout [4][DIM_F][DIM_T]. */
    private fun fillModelInput(segment: Array<FloatArray>, input: FloatArray) {
        val re = FloatArray(N_FFT)
        val im = FloatArray(N_FFT)
        for (ch in 0..1) {
            for (t in 0 until DIM_T) {
                val start = t * HOP - N_FFT / 2
                for (i in 0 until N_FFT) {
                    val idx = reflectIndex(start + i, CHUNK)
                    re[i] = segment[ch][idx] * window[i]
                    im[i] = 0f
                }
                fft(re, im, inverse = false)
                val realBase = (ch * 2) * DIM_F * DIM_T
                val imagBase = (ch * 2 + 1) * DIM_F * DIM_T
                for (f in 0 until DIM_F) {
                    input[realBase + f * DIM_T + t] = re[f]
                    input[imagBase + f * DIM_T + t] = im[f]
                }
            }
        }
    }

    /** Inverse STFT of the model output [4][DIM_F][DIM_T] back to a stereo chunk. */
    private fun inverseStft(output: Array<Array<FloatArray>>): Array<FloatArray> {
        val result = Array(2) { FloatArray(CHUNK) }
        val envelope = FloatArray(CHUNK)
        for (t in 0 until DIM_T) {
            val start = t * HOP - N_FFT / 2
            for (i in 0 until N_FFT) {
                val idx = start + i
                if (idx in 0 until CHUNK) envelope[idx] += window[i] * window[i]
            }
        }
        val re = FloatArray(N_FFT)
        val im = FloatArray(N_FFT)
        for (ch in 0..1) {
            for (t in 0 until DIM_T) {
                java.util.Arrays.fill(re, 0f)
                java.util.Arrays.fill(im, 0f)
                for (f in 0 until DIM_F) {
                    re[f] = output[ch * 2][f][t]
                    im[f] = output[ch * 2 + 1][f][t]
                }
                // Hermitian symmetry for a real signal; Nyquist bin stays zero.
                for (f in 1 until N_FFT / 2) {
                    re[N_FFT - f] = re[f]
                    im[N_FFT - f] = -im[f]
                }
                fft(re, im, inverse = true)
                val start = t * HOP - N_FFT / 2
                for (i in 0 until N_FFT) {
                    val idx = start + i
                    if (idx in 0 until CHUNK) {
                        result[ch][idx] += re[i] * window[i]
                    }
                }
            }
            for (i in 0 until CHUNK) {
                if (envelope[i] > 1e-10f) result[ch][i] /= envelope[i]
            }
        }
        return result
    }

    private fun reflectIndex(index: Int, length: Int): Int {
        var i = index
        while (i < 0 || i >= length) {
            i = if (i < 0) -i else 2 * length - 2 - i
        }
        return i
    }

    /** Iterative radix-2 FFT. Inverse includes 1/N scaling. */
    private fun fft(re: FloatArray, im: FloatArray, inverse: Boolean) {
        val n = re.size
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while (j and bit != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j or bit
            if (i < j) {
                var tmp = re[i]
                re[i] = re[j]
                re[j] = tmp
                tmp = im[i]
                im[i] = im[j]
                im[j] = tmp
            }
        }
        var len = 2
        while (len <= n) {
            val angle = (if (inverse) 2.0 else -2.0) * PI / len
            val wRe = cos(angle).toFloat()
            val wIm = sin(angle).toFloat()
            var i = 0
            while (i < n) {
                var curRe = 1f
                var curIm = 0f
                for (k in 0 until len / 2) {
                    val uRe = re[i + k]
                    val uIm = im[i + k]
                    val vRe = re[i + k + len / 2] * curRe - im[i + k + len / 2] * curIm
                    val vIm = re[i + k + len / 2] * curIm + im[i + k + len / 2] * curRe
                    re[i + k] = uRe + vRe
                    im[i + k] = uIm + vIm
                    re[i + k + len / 2] = uRe - vRe
                    im[i + k + len / 2] = uIm - vIm
                    val nextRe = curRe * wRe - curIm * wIm
                    curIm = curRe * wIm + curIm * wRe
                    curRe = nextRe
                }
                i += len
            }
            len = len shl 1
        }
        if (inverse) {
            for (i in 0 until n) {
                re[i] = re[i] / n
                im[i] = im[i] / n
            }
        }
    }

    /** Minimal reader for the 44.1kHz stereo 16-bit WAV produced by FFmpeg. */
    private class WavReader(file: File) {
        private val raf = RandomAccessFile(file, "r")
        private val dataOffset: Long
        val totalSamples: Long

        init {
            val header = ByteArray(12)
            raf.readFully(header)
            var offset = -1L
            var dataSize = 0L
            while (raf.filePointer < raf.length() - 8) {
                val chunkId = ByteArray(4)
                raf.readFully(chunkId)
                val size = readIntLE()
                if (String(chunkId) == "data") {
                    offset = raf.filePointer
                    dataSize = size.toLong() and 0xFFFFFFFFL
                    break
                }
                raf.seek(raf.filePointer + size + (size % 2))
            }
            check(offset >= 0) { "Invalid WAV file" }
            dataOffset = offset
            totalSamples = dataSize / 4 // stereo 16-bit
        }

        private fun readIntLE(): Int {
            val b = ByteArray(4)
            raf.readFully(b)
            return (b[0].toInt() and 0xFF) or
                ((b[1].toInt() and 0xFF) shl 8) or
                ((b[2].toInt() and 0xFF) shl 16) or
                ((b[3].toInt() and 0xFF) shl 24)
        }

        fun readStereo(startSample: Long, count: Int): Array<FloatArray> {
            val result = Array(2) { FloatArray(count) }
            val available = min(count.toLong(), totalSamples - startSample).toInt()
            if (available <= 0) return result
            raf.seek(dataOffset + startSample * 4)
            val bytes = ByteArray(available * 4)
            raf.readFully(bytes)
            for (i in 0 until available) {
                val left =
                    ((bytes[i * 4].toInt() and 0xFF) or (bytes[i * 4 + 1].toInt() shl 8)) / 32768f
                val right =
                    ((bytes[i * 4 + 2].toInt() and 0xFF) or (bytes[i * 4 + 3].toInt() shl 8)) /
                        32768f
                result[0][i] = left
                result[1][i] = right
            }
            return result
        }

        fun close() = raf.close()
    }

    private class WavWriter(file: File, totalSamples: Long) {
        private val raf = RandomAccessFile(file, "rw")
        private var written = 0L

        init {
            raf.setLength(0)
            val dataSize = totalSamples * 4
            raf.writeBytes("RIFF")
            writeIntLE((36 + dataSize).toInt())
            raf.writeBytes("WAVEfmt ")
            writeIntLE(16)
            writeShortLE(1) // PCM
            writeShortLE(2) // stereo
            writeIntLE(SAMPLE_RATE)
            writeIntLE(SAMPLE_RATE * 4)
            writeShortLE(4)
            writeShortLE(16)
            raf.writeBytes("data")
            writeIntLE(dataSize.toInt())
        }

        private fun writeIntLE(value: Int) {
            raf.write(value and 0xFF)
            raf.write((value shr 8) and 0xFF)
            raf.write((value shr 16) and 0xFF)
            raf.write((value shr 24) and 0xFF)
        }

        private fun writeShortLE(value: Int) {
            raf.write(value and 0xFF)
            raf.write((value shr 8) and 0xFF)
        }

        fun writeStereo(channels: Array<FloatArray>, count: Int) {
            val bytes = ByteArray(count * 4)
            for (i in 0 until count) {
                for (ch in 0..1) {
                    val sample =
                        (channels[ch][i].coerceIn(-1f, 1f) * 32767f).toInt()
                    bytes[i * 4 + ch * 2] = (sample and 0xFF).toByte()
                    bytes[i * 4 + ch * 2 + 1] = ((sample shr 8) and 0xFF).toByte()
                }
            }
            raf.write(bytes)
            written += count
        }

        fun close() = raf.close()
    }
}
