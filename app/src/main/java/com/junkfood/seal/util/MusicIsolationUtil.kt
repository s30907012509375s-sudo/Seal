package com.junkfood.seal.util

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.media.MediaScannerConnection
import android.util.Log
import java.io.File
import java.io.RandomAccessFile
import java.nio.FloatBuffer
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin
import com.yausername.aria2c.Aria2c
import com.yausername.ffmpeg.FFmpeg
import com.yausername.youtubedl_android.YoutubeDL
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

    // MDX-Net parameters verified against TRvlvr model_data.json
    // (UVR_MDXNET_1_9703 tail MD5: a3cd63058945e777505c01d2507daf37).
    // Note: sherpa-onnx's embedded metadata mistakenly writes n_fft=4096
    // (dim_f * 2), whereas the actual model was trained with n_fft=6144
    // (3073 bins, keeping bins 0..2047 and zero-padding bins 2048..3072).
    private const val SAMPLE_RATE = 44100
    private const val N_FFT = 6144
    private const val HALF_FFT = N_FFT / 2 // 3072
    private const val HOP = 1024
    private const val DIM_F = 2048
    private const val DIM_T = 256
    private const val CHUNK = HOP * (DIM_T - 1) // 261120 samples per chunk
    private const val OVERLAP = 8192 // ~0.186s, still > N_FFT (6144) for clean cross-fade
    private const val STEP = CHUNK - OVERLAP
    private const val COMPENSATE = 1.03f

    private val window =
        FloatArray(N_FFT) { i -> (0.5 - 0.5 * cos(2.0 * PI * i / N_FFT)).toFloat() }

    private val olaEnvelope =
        FloatArray(CHUNK).also { env ->
            for (t in 0 until DIM_T) {
                val start = t * HOP - HALF_FFT
                for (i in 0 until N_FFT) {
                    val idx = start + i
                    if (idx in 0 until CHUNK) env[idx] += window[i] * window[i]
                }
            }
        }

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
        val diagnostics = StringBuilder()
        return try {
            val envInfo = prepareYoutubeDlFfmpegEnv(context, diagnostics)
            val ffmpeg = findFfmpeg(context, envInfo, diagnostics)
                ?: error(buildFfmpegNotFoundMessage(diagnostics))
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
                envInfo,
                workDir,
                diagnostics,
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
            runProcess(command, envInfo, workDir, diagnostics)
            if (!muxed.exists() || muxed.length() == 0L) error("Output file was not created")
            val saved = copyToDestination(context, muxed, output)
            muxed.delete()
            MediaScannerConnection.scanFile(
                context.applicationContext,
                arrayOf(saved.absolutePath),
                null,
                null,
            )
            onProgress(100, "Music isolation finished")
            saved.absolutePath
        } catch (e: Throwable) {
            Log.e(TAG, "Music isolation failed", e)
            lastError = "${e.javaClass.simpleName}: ${e.message ?: "unknown error"}"
            writeDiagnosticLog(context, input, lastError!!, e, diagnostics.toString())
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
        diagnostics: String? = null,
    ) {
        val text = buildString {
            appendLine("Jeal music isolation failure")
            appendLine("Time: ${java.util.Date()}")
            appendLine("Input: ${input.absolutePath} (exists=${input.exists()}, size=${input.length()})")
            appendLine("Reason: $reason")
            appendLine("Android: ${android.os.Build.VERSION.RELEASE} (API ${android.os.Build.VERSION.SDK_INT})")
            appendLine("Device: ${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}")
            appendLine("ABIs: ${android.os.Build.SUPPORTED_ABIS.joinToString()}")
            if (!diagnostics.isNullOrBlank()) {
                appendLine()
                appendLine("--- FFmpeg Diagnostics ---")
                append(diagnostics)
                if (!diagnostics.endsWith('\n')) appendLine()
            }
            cause?.let {
                appendLine()
                appendLine("--- Stack Trace ---")
                appendLine(it.stackTraceToString())
            }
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

    private data class FfmpegEnv(
        val nativeDir: File?,
        val pythonDir: File,
        val ffmpegDir: File,
        val aria2cDir: File,
        val ldLibraryPath: String,
        val sslCertFile: File,
        val pythonHome: File,
        val tmpDir: String,
    )

    /**
     * Mirrors youtubedl-android's own initialization and environment layout:
     * - Binary: <nativeLibraryDir>/libffmpeg.so
     * - Extracted shared libraries:
     *     <noBackupFilesDir>/youtubedl-android/packages/python/usr/lib
     *     <noBackupFilesDir>/youtubedl-android/packages/ffmpeg/usr/lib
     *     <noBackupFilesDir>/youtubedl-android/packages/aria2c/usr/lib
     *
     * com.yausername.ffmpeg.FFmpeg only exposes init()/getInstance() and does not provide
     * a direct execute() API; Seal itself only runs FFmpeg indirectly via yt-dlp.
     * Calling init() here is @Synchronized and idempotent, so if App.onCreate's async init
     * is still running this waits for it to finish before locating/running libffmpeg.so.
     */
    private fun prepareYoutubeDlFfmpegEnv(context: Context, diagnostics: StringBuilder): FfmpegEnv {
        val appContext = context.applicationContext
        diagnostics.appendLine("Ensuring youtubedl-android / FFmpeg initialization...")
        try {
            YoutubeDL.getInstance().init(appContext)
            diagnostics.appendLine("  YoutubeDL.init: OK")
        } catch (e: Throwable) {
            diagnostics.appendLine("  YoutubeDL.init: FAILED (${e.javaClass.simpleName}: ${e.message})")
            Log.w(TAG, "YoutubeDL.init failed before isolation", e)
        }
        try {
            FFmpeg.getInstance().init(appContext)
            diagnostics.appendLine("  FFmpeg.init: OK")
        } catch (e: Throwable) {
            diagnostics.appendLine("  FFmpeg.init: FAILED (${e.javaClass.simpleName}: ${e.message})")
            Log.w(TAG, "FFmpeg.init failed before isolation", e)
        }
        try {
            Aria2c.getInstance().init(appContext)
            diagnostics.appendLine("  Aria2c.init: OK")
        } catch (e: Throwable) {
            diagnostics.appendLine("  Aria2c.init: FAILED (${e.javaClass.simpleName}: ${e.message})")
            Log.w(TAG, "Aria2c.init failed before isolation", e)
        }

        val baseDir = File(appContext.noBackupFilesDir, YoutubeDL.baseName)
        val packagesDir = File(baseDir, "packages")
        val pythonDir = File(packagesDir, "python")
        val ffmpegDir = File(packagesDir, "ffmpeg")
        val aria2cDir = File(packagesDir, "aria2c")
        val nativeDir = appContext.applicationInfo.nativeLibraryDir?.let { File(it) }

        val pythonLibDir = File(pythonDir, "usr/lib")
        val ffmpegLibDir = File(ffmpegDir, "usr/lib")
        val aria2cLibDir = File(aria2cDir, "usr/lib")
        val ldLibraryPath =
            listOf(pythonLibDir, ffmpegLibDir, aria2cLibDir).joinToString(":") { it.absolutePath }

        val sslCertFile = File(pythonDir, "usr/etc/tls/cert.pem")
        val pythonHome = File(pythonDir, "usr")
        val tmpDir = appContext.cacheDir.absolutePath

        diagnostics.appendLine("Environment layout:")
        diagnostics.appendLine("  nativeLibraryDir: ${nativeDir?.absolutePath} (exists=${nativeDir?.exists()})")
        if (nativeDir != null && nativeDir.exists()) {
            val libs = nativeDir.listFiles()?.sortedBy { it.name }
                ?.joinToString(", ") { "${it.name}(${it.length()})" } ?: "(unreadable)"
            diagnostics.appendLine("  nativeLibraryDir contents: $libs")
        }
        diagnostics.appendLine("  baseDir: ${baseDir.absolutePath} (exists=${baseDir.exists()})")
        for ((label, dir) in listOf(
            "python/usr/lib" to pythonLibDir,
            "ffmpeg/usr/lib" to ffmpegLibDir,
            "aria2c/usr/lib" to aria2cLibDir,
        )) {
            val count = if (dir.exists()) dir.listFiles()?.size ?: -1 else -1
            diagnostics.appendLine("  $label: ${dir.absolutePath} (exists=${dir.exists()}, entries=$count)")
        }
        diagnostics.appendLine("  LD_LIBRARY_PATH: $ldLibraryPath")
        diagnostics.appendLine("  TMPDIR: $tmpDir")
        diagnostics.appendLine("  SSL_CERT_FILE: ${sslCertFile.absolutePath} (exists=${sslCertFile.exists()})")
        diagnostics.appendLine("  PYTHONHOME: ${pythonHome.absolutePath} (exists=${pythonHome.exists()})")

        return FfmpegEnv(
            nativeDir = nativeDir,
            pythonDir = pythonDir,
            ffmpegDir = ffmpegDir,
            aria2cDir = aria2cDir,
            ldLibraryPath = ldLibraryPath,
            sslCertFile = sslCertFile,
            pythonHome = pythonHome,
            tmpDir = tmpDir,
        )
    }

    private fun buildFfmpegNotFoundMessage(diagnostics: StringBuilder): String {
        val lastFail =
            diagnostics.lineSequence()
                .lastOrNull { it.trimStart().startsWith("-> FAILED") }
                ?.trim()
        return if (lastFail != null) {
            "FFmpeg binary not runnable ($lastFail)"
        } else {
            "FFmpeg binary not found"
        }
    }

    private fun findFfmpeg(
        context: Context,
        envInfo: FfmpegEnv,
        diagnostics: StringBuilder,
    ): File? {
        // Primary path matches YoutubeDL.kt: <nativeLibraryDir>/libffmpeg.so.
        // Fallbacks cover usr/bin/ffmpeg inside extracted packages and any other
        // ffmpeg/libffmpeg.so under youtubedl-android/noBackupFilesDir/filesDir.
        val candidates = linkedSetOf<File>()
        if (envInfo.nativeDir != null) {
            candidates += File(envInfo.nativeDir, "libffmpeg.so")
            candidates += File(envInfo.nativeDir, "ffmpeg")
        }
        candidates += File(envInfo.ffmpegDir, "usr/bin/ffmpeg")

        val baseDir = File(context.applicationContext.noBackupFilesDir, YoutubeDL.baseName)
        val roots =
            listOfNotNull(
                baseDir,
                context.applicationContext.noBackupFilesDir,
                context.applicationContext.filesDir,
            )
        for (root in roots) {
            if (!root.exists()) continue
            root.walkTopDown().maxDepth(6).forEach {
                if (it.isFile && (it.name == "ffmpeg" || it.name == "libffmpeg.so")) {
                    candidates += it
                }
            }
        }

        diagnostics.appendLine("Checking ${candidates.size} FFmpeg candidate(s):")
        for (candidate in candidates) {
            val exists = candidate.exists()
            val size = if (exists) candidate.length() else -1L
            val canExecBefore = if (exists) candidate.canExecute() else false
            if (!exists) {
                diagnostics.appendLine("  [MISS] ${candidate.absolutePath}")
                continue
            }
            if (!canExecBefore) {
                try {
                    candidate.setExecutable(true, false)
                } catch (e: Exception) {
                    // Files in nativeLibraryDir are not app-owned; ignore permission change errors.
                }
            }
            val canExecAfter = candidate.canExecute()
            diagnostics.appendLine(
                "  [TRY]  ${candidate.absolutePath} (size=$size, canExecute=$canExecAfter)"
            )
            val parent = candidate.parentFile
            val candidateEnv =
                if (parent != null && parent != envInfo.nativeDir) {
                    val extra = buildList {
                        add(envInfo.ldLibraryPath)
                        add(parent.absolutePath)
                        parent.parentFile?.let { grandParent ->
                            val siblingLib = File(grandParent, "lib")
                            if (siblingLib.exists()) add(siblingLib.absolutePath)
                        }
                    }.distinct().joinToString(":")
                    envInfo.copy(ldLibraryPath = extra)
                } else {
                    envInfo
                }
            try {
                runProcess(listOf(candidate.absolutePath, "-version"), candidateEnv)
                diagnostics.appendLine("    -> OK (selected)")
                Log.d(TAG, "Using FFmpeg at ${candidate.absolutePath}")
                return candidate
            } catch (e: Throwable) {
                val msg = (e.message ?: e.javaClass.simpleName).replace('\n', ' ').take(400)
                diagnostics.appendLine("    -> FAILED: ${e.javaClass.simpleName}: $msg")
                Log.w(TAG, "FFmpeg candidate not runnable: ${candidate.absolutePath}", e)
            }
        }
        return null
    }

    private fun runProcess(
        command: List<String>,
        envInfo: FfmpegEnv,
        workDir: File? = null,
        diagnostics: StringBuilder? = null,
    ) {
        val builder = ProcessBuilder(command).redirectErrorStream(true)
        if (workDir != null && workDir.exists()) {
            builder.directory(workDir)
        }
        val env = builder.environment()
        // Mirror YoutubeDL.execute() environment variables.
        env["LD_LIBRARY_PATH"] = envInfo.ldLibraryPath
        env["TMPDIR"] = envInfo.tmpDir
        val systemPath = System.getenv("PATH")
        val extraBin = envInfo.nativeDir?.absolutePath
        if (extraBin != null) {
            env["PATH"] = if (systemPath.isNullOrEmpty()) extraBin else "$systemPath:$extraBin"
        }
        if (envInfo.sslCertFile.exists()) {
            env["SSL_CERT_FILE"] = envInfo.sslCertFile.absolutePath
        }
        if (envInfo.pythonHome.exists()) {
            env["PYTHONHOME"] = envInfo.pythonHome.absolutePath
            env["HOME"] = envInfo.pythonHome.absolutePath
        }
        val process = builder.start()
        val output = process.inputStream.bufferedReader().readText()
        val code = process.waitFor()
        if (code != 0) {
            val tail = output.takeLast(1200)
            diagnostics?.appendLine("Command failed (exit=$code): ${command.joinToString(" ")}")
            diagnostics?.appendLine("Output tail:\n$tail")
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
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
        val sessionOptions =
            OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(threads)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                runCatching { addXnnpack(mapOf("intra_op_num_threads" to threads.toString())) }
                    .onFailure { Log.w(TAG, "XNNPACK unavailable, falling back to CPU EP", it) }
            }
        env.createSession(model.absolutePath, sessionOptions).use { session ->
            val fft = Fft6144()
            val inputBuffer = FloatArray(4 * DIM_F * DIM_T)
            val outputBuffer = FloatArray(4 * DIM_F * DIM_T)
            var carry = FloatArray(2 * OVERLAP)
            var pos = 0L
            var first = true
            while (pos < totalSamples) {
                val isLast = pos + CHUNK >= totalSamples
                val segment = reader.readStereo(pos, CHUNK) // [2][CHUNK], zero padded
                fillModelInput(segment, inputBuffer, fft)
                val shape = longArrayOf(1, 4, DIM_F.toLong(), DIM_T.toLong())
                OnnxTensor.createTensor(env, FloatBuffer.wrap(inputBuffer), shape).use { tensor ->
                    session.run(mapOf("input" to tensor)).use { result ->
                        val outTensor = result[0] as OnnxTensor
                        outTensor.floatBuffer.get(outputBuffer)
                    }
                }
                val vocals = inverseStft(outputBuffer, fft) // [2][CHUNK]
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
                val emit =
                    if (isLast) (totalSamples - pos).coerceAtMost(CHUNK.toLong()).toInt()
                    else min(STEP.toLong(), totalSamples - pos).toInt()
                writer.writeStereo(vocals, emit)
                if (isLast) break
                val newCarry = FloatArray(2 * OVERLAP)
                for (ch in 0..1) {
                    System.arraycopy(vocals[ch], STEP, newCarry, ch * OVERLAP, OVERLAP)
                }
                carry = newCarry
                first = false
                pos += STEP
                onProgress(((pos * 100) / totalSamples.coerceAtLeast(1)).toInt().coerceIn(0, 100))
            }
        }
        writer.close()
        reader.close()
    }

    /** STFT of a stereo chunk into the model input layout [4][DIM_F][DIM_T]. */
    private fun fillModelInput(segment: Array<FloatArray>, input: FloatArray, fft: Fft6144) {
        val re = FloatArray(N_FFT)
        val im = FloatArray(N_FFT)
        for (ch in 0..1) {
            for (t in 0 until DIM_T) {
                val start = t * HOP - HALF_FFT
                for (i in 0 until N_FFT) {
                    val idx = reflectIndex(start + i, CHUNK)
                    re[i] = segment[ch][idx] * window[i]
                    im[i] = 0f
                }
                fft.compute(re, im, inverse = false)
                val realBase = (ch * 2) * DIM_F * DIM_T
                val imagBase = (ch * 2 + 1) * DIM_F * DIM_T
                // Zero out bins 0..2 matching official UVR5 MDX-Net inference.
                for (f in 0 until DIM_F) {
                    input[realBase + f * DIM_T + t] = if (f < 3) 0f else re[f]
                    input[imagBase + f * DIM_T + t] = if (f < 3) 0f else im[f]
                }
            }
        }
    }

    /** Inverse STFT of the model output [4][DIM_F][DIM_T] back to a stereo chunk. */
    private fun inverseStft(output: FloatArray, fft: Fft6144): Array<FloatArray> {
        val result = Array(2) { FloatArray(CHUNK) }
        val re = FloatArray(N_FFT)
        val im = FloatArray(N_FFT)
        for (ch in 0..1) {
            val realBase = (ch * 2) * DIM_F * DIM_T
            val imagBase = (ch * 2 + 1) * DIM_F * DIM_T
            for (t in 0 until DIM_T) {
                java.util.Arrays.fill(re, 0f)
                java.util.Arrays.fill(im, 0f)
                for (f in 0 until DIM_F) {
                    re[f] = output[realBase + f * DIM_T + t] * COMPENSATE
                    im[f] = output[imagBase + f * DIM_T + t] * COMPENSATE
                }
                // Bins DIM_F..HALF_FFT stay zero (freq_pad); mirror 1..DIM_F-1 for a real signal.
                for (f in 1 until DIM_F) {
                    re[N_FFT - f] = re[f]
                    im[N_FFT - f] = -im[f]
                }
                fft.compute(re, im, inverse = true)
                val start = t * HOP - HALF_FFT
                for (i in 0 until N_FFT) {
                    val idx = start + i
                    if (idx in 0 until CHUNK) {
                        result[ch][idx] += re[i] * window[i]
                    }
                }
            }
            for (i in 0 until CHUNK) {
                val e = olaEnvelope[i]
                if (e > 1e-10f) result[ch][i] /= e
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

    /**
     * Mixed-radix Cooley-Tukey FFT for N = 6144 = 3 * 2048 (matching UVR_MDXNET_1_9703).
     * Splits the input into three length-2048 radix-2 FFTs and combines with a 3-point DFT.
     * Inverse includes 1/N scaling. Precomputes twiddle factors and reuses scratch buffers.
     */
    private class Fft6144 {
        private val sub = 2048
        private val n = 6144
        private val sqrt3Over2 = (kotlin.math.sqrt(3.0) / 2.0).toFloat()

        private val bitRev =
            IntArray(sub).also { table ->
                var j = 0
                for (i in 1 until sub) {
                    var bit = sub shr 1
                    while (j and bit != 0) {
                        j = j xor bit
                        bit = bit shr 1
                    }
                    j = j or bit
                    table[i] = j
                }
            }

        private val tw1Re = FloatArray(sub) { k -> cos(2.0 * PI * k / n).toFloat() }
        private val tw1Im = FloatArray(sub) { k -> sin(2.0 * PI * k / n).toFloat() }
        private val tw2Re = FloatArray(sub) { k -> cos(4.0 * PI * k / n).toFloat() }
        private val tw2Im = FloatArray(sub) { k -> sin(4.0 * PI * k / n).toFloat() }

        private val r0Re = FloatArray(sub)
        private val r0Im = FloatArray(sub)
        private val r1Re = FloatArray(sub)
        private val r1Im = FloatArray(sub)
        private val r2Re = FloatArray(sub)
        private val r2Im = FloatArray(sub)

        private val subStageRe = FloatArray(sub / 2)
        private val subStageIm = FloatArray(sub / 2)

        fun compute(re: FloatArray, im: FloatArray, inverse: Boolean) {
            for (m in 0 until sub) {
                val i0 = m * 3
                r0Re[m] = re[i0]
                r0Im[m] = im[i0]
                r1Re[m] = re[i0 + 1]
                r1Im[m] = im[i0 + 1]
                r2Re[m] = re[i0 + 2]
                r2Im[m] = im[i0 + 2]
            }
            fftRadix2(r0Re, r0Im, inverse)
            fftRadix2(r1Re, r1Im, inverse)
            fftRadix2(r2Re, r2Im, inverse)

            val twSign = if (inverse) 1f else -1f
            val w3Im = if (inverse) sqrt3Over2 else -sqrt3Over2
            val invN = if (inverse) 1f / n else 1f
            for (k in 0 until sub) {
                val aRe = r0Re[k]
                val aIm = r0Im[k]

                val w1r = tw1Re[k]
                val w1i = twSign * tw1Im[k]
                val bRe = r1Re[k] * w1r - r1Im[k] * w1i
                val bIm = r1Re[k] * w1i + r1Im[k] * w1r

                val w2r = tw2Re[k]
                val w2i = twSign * tw2Im[k]
                val cRe = r2Re[k] * w2r - r2Im[k] * w2i
                val cIm = r2Re[k] * w2i + r2Im[k] * w2r

                val t1Re = bRe + cRe
                val t1Im = bIm + cIm
                val t2Re = bRe - cRe
                val t2Im = bIm - cIm

                val mRe = aRe - 0.5f * t1Re
                val mIm = aIm - 0.5f * t1Im
                val sRe = w3Im * t2Im
                val sIm = w3Im * t2Re

                re[k] = (aRe + t1Re) * invN
                im[k] = (aIm + t1Im) * invN
                re[k + sub] = (mRe - sRe) * invN
                im[k + sub] = (mIm + sIm) * invN
                re[k + 2 * sub] = (mRe + sRe) * invN
                im[k + 2 * sub] = (mIm - sIm) * invN
            }
        }

        private fun fftRadix2(re: FloatArray, im: FloatArray, inverse: Boolean) {
            for (i in 0 until sub) {
                val j = bitRev[i]
                if (i < j) {
                    var tmp = re[i]
                    re[i] = re[j]
                    re[j] = tmp
                    tmp = im[i]
                    im[i] = im[j]
                    im[j] = tmp
                }
            }
            val sign = if (inverse) 2.0 else -2.0
            var len = 2
            while (len <= sub) {
                val half = len shr 1
                val step = sign * PI / len
                for (k in 0 until half) {
                    val a = step * k
                    subStageRe[k] = cos(a).toFloat()
                    subStageIm[k] = sin(a).toFloat()
                }
                var i = 0
                while (i < sub) {
                    for (k in 0 until half) {
                        val wr = subStageRe[k]
                        val wi = subStageIm[k]
                        val idx1 = i + k
                        val idx2 = idx1 + half
                        val uRe = re[idx1]
                        val uIm = im[idx1]
                        val vRe = re[idx2] * wr - im[idx2] * wi
                        val vIm = re[idx2] * wi + im[idx2] * wr
                        re[idx1] = uRe + vRe
                        im[idx1] = uIm + vIm
                        re[idx2] = uRe - vRe
                        im[idx2] = uIm - vIm
                    }
                    i += len
                }
                len = len shl 1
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
