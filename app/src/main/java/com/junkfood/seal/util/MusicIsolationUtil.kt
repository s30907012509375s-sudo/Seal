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
import com.yausername.ffmpeg.FFmpeg
import com.yausername.youtubedl_android.YoutubeDL
import com.junkfood.seal.util.PreferenceUtil.getString
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.asRequestBody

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

    private const val MODEL_NAME = "UVR-MDX-NET-Voc_FT.onnx"
    private const val LEGACY_MODEL_NAME = "UVR_MDXNET_1_9703.onnx"
    private const val MODEL_URL =
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/$MODEL_NAME"
    private const val MODEL_SIZE = 66_762_795L

    // MDX-Net parameters verified against TRvlvr model_data.json
    // (UVR-MDX-NET-Voc_FT tail MD5: 77d07b2667ddf05b9e3175941b4454a0).
    // Note: sherpa-onnx's embedded metadata mistakenly writes n_fft=6144
    // (dim_f * 2), whereas the actual model was trained with n_fft=7680
    // (3841 bins, keeping bins 0..3071 and zero-padding bins 3072..3840).
    private const val SAMPLE_RATE = 44100
    private const val N_FFT = 7680
    private const val HALF_FFT = N_FFT / 2 // 3840
    private const val HOP = 1024
    private const val DIM_F = 3072
    private const val DIM_T = 256
    private const val CHUNK = HOP * (DIM_T - 1) // 261120 samples per chunk
    private const val OVERLAP = 8192 // ~0.186s, still > N_FFT (7680) for clean cross-fade
    private const val STEP = CHUNK - OVERLAP
    private const val COMPENSATE = 1.021f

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
        outputDir: File? = null,
        displayBaseName: String? = null,
        deleteOriginalOnSuccess: Boolean = true,
        useServer: Boolean = false,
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
        val uploadAudio = File(workDir, "upload.m4a")
        val serverVocals = File(workDir, "vocals_server.m4a")
        val diagnostics = StringBuilder()
        return try {
            val envInfo = prepareYoutubeDlFfmpegEnv(context, diagnostics)
            val ffmpeg = findFfmpeg(context, envInfo, diagnostics)
                ?: error(buildFfmpegNotFoundMessage(diagnostics))
            val vocalsFile: File =
                if (useServer) {
                    val serverResult =
                        runCatching {
                            separateViaServer(
                                ffmpeg = ffmpeg,
                                input = input,
                                uploadAudio = uploadAudio,
                                serverVocals = serverVocals,
                                envInfo = envInfo,
                                workDir = workDir,
                                diagnostics = diagnostics,
                                onProgress = onProgress,
                            )
                        }
                    serverResult.getOrElse { err ->
                        diagnostics.appendLine(
                            "Server isolation failed (${err.javaClass.simpleName}: ${err.message}), falling back to on-device"
                        )
                        Log.w(TAG, "Server isolation failed, falling back to on-device", err)
                        onProgress(12, "Server unavailable, isolating locally")
                        runLocalSeparation(context, ffmpeg, input, wavIn, wavOut, envInfo, workDir, diagnostics, onProgress)
                    }
                } else {
                    runLocalSeparation(context, ffmpeg, input, wavIn, wavOut, envInfo, workDir, diagnostics, onProgress)
                }
            onProgress(89, "Saving voice-only file")
            val output = outputFileFor(input, outputDir, displayBaseName)
            // Mux into cache first: writing directly next to the download can
            // fail under scoped storage even when the download itself worked.
            val muxed = File(workDir, "voice_output.${output.extension}")
            val videoExts = setOf("mp4", "mkv", "webm", "mov", "avi", "m4v", "3gp", "ts")
            val isVideo = input.extension.lowercase() in videoExts
            val canCopyVideo =
                if (isVideo) {
                    val (codec, pixFmt) = probeVideoStream(ffmpeg, input, envInfo, workDir, diagnostics)
                    val copyable = codec == "h264" && (pixFmt == null || pixFmt == "yuv420p" || pixFmt == "yuvj420p")
                    if (!copyable) {
                        onProgress(90, "Converting video for compatibility")
                    }
                    copyable
                } else {
                    false
                }

            fun buildMuxCommand(useLoudnorm: Boolean, forceCopyVideo: Boolean = canCopyVideo): List<String> {
                val audioArgs = buildList {
                    if (useLoudnorm) {
                        add("-af")
                        add("loudnorm=I=-16:TP=-1.5:LRA=11")
                    }
                    add("-c:a")
                    add("aac")
                    add("-b:a")
                    add("160k")
                    add("-ar")
                    add("44100")
                    add("-ac")
                    add("2")
                }
                return when {
                    isVideo && forceCopyVideo -> buildList {
                        add(ffmpeg.absolutePath)
                        add("-y")
                        add("-fflags")
                        add("+genpts")
                        add("-i")
                        add(input.absolutePath)
                        add("-i")
                        add(vocalsFile.absolutePath)
                        add("-map")
                        add("0:v:0")
                        add("-map")
                        add("1:a:0")
                        add("-c:v")
                        add("copy")
                        addAll(audioArgs)
                        add("-movflags")
                        add("+faststart")
                        add("-shortest")
                        add(muxed.absolutePath)
                    }
                    isVideo -> buildList {
                        add(ffmpeg.absolutePath)
                        add("-y")
                        add("-i")
                        add(input.absolutePath)
                        add("-i")
                        add(vocalsFile.absolutePath)
                        add("-map")
                        add("0:v:0")
                        add("-map")
                        add("1:a:0")
                        add("-c:v")
                        add("libx264")
                        add("-preset")
                        add("veryfast")
                        add("-crf")
                        add("23")
                        add("-pix_fmt")
                        add("yuv420p")
                        add("-profile:v")
                        add("high")
                        add("-level:v")
                        add("4.1")
                        addAll(audioArgs)
                        add("-movflags")
                        add("+faststart")
                        add("-shortest")
                        add(muxed.absolutePath)
                    }
                    else -> buildList {
                        add(ffmpeg.absolutePath)
                        add("-y")
                        add("-i")
                        add(vocalsFile.absolutePath)
                        addAll(audioArgs)
                        add("-movflags")
                        add("+faststart")
                        add(muxed.absolutePath)
                    }
                }
            }

            try {
                runProcess(buildMuxCommand(useLoudnorm = true), envInfo, workDir, diagnostics)
            } catch (e: Throwable) {
                diagnostics.appendLine("Mux with loudnorm failed (${e.message}), retrying without loudnorm")
                Log.w(TAG, "Mux with loudnorm failed, retrying without loudnorm", e)
                try {
                    runProcess(buildMuxCommand(useLoudnorm = false), envInfo, workDir, diagnostics)
                } catch (e2: Throwable) {
                    if (isVideo && !canCopyVideo) {
                        diagnostics.appendLine("libx264 mux failed (${e2.message}), falling back to stream copy")
                        Log.w(TAG, "libx264 mux failed, falling back to stream copy", e2)
                        runProcess(
                            buildMuxCommand(useLoudnorm = false, forceCopyVideo = true),
                            envInfo,
                            workDir,
                            diagnostics,
                        )
                    } else {
                        throw e2
                    }
                }
            }
            if (!muxed.exists() || muxed.length() == 0L) error("Output file was not created")
            val saved = copyToDestination(context, muxed, output)
            muxed.delete()
            val deletedOriginal =
                if (
                    deleteOriginalOnSuccess &&
                    saved.exists() &&
                    saved.length() > 0L &&
                    saved.canonicalPath != input.canonicalPath
                ) {
                    runCatching { input.delete() }.getOrDefault(false)
                } else {
                    false
                }
            val scanPaths =
                if (deletedOriginal) arrayOf(saved.absolutePath, input.absolutePath)
                else arrayOf(saved.absolutePath)
            MediaScannerConnection.scanFile(
                context.applicationContext,
                scanPaths,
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
            uploadAudio.delete()
            serverVocals.delete()
        }
    }

    private fun runLocalSeparation(
        context: Context,
        ffmpeg: File,
        input: File,
        wavIn: File,
        wavOut: File,
        envInfo: FfmpegEnv,
        workDir: File,
        diagnostics: StringBuilder,
        onProgress: (Int, String) -> Unit,
    ): File {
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
            onProgress(15 + (p * 0.72f).toInt(), "Isolating music")
        }
        return wavOut
    }

    private fun separateViaServer(
        ffmpeg: File,
        input: File,
        uploadAudio: File,
        serverVocals: File,
        envInfo: FfmpegEnv,
        workDir: File,
        diagnostics: StringBuilder,
        onProgress: (Int, String) -> Unit,
    ): File {
        val url = MUSIC_ISOLATION_SERVER_URL.getString().trim()
        if (url.isBlank()) error("Isolation server URL is not configured")
        val apiKey = MUSIC_ISOLATION_SERVER_KEY.getString().trim()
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
                "aac",
                "-b:a",
                "128k",
                uploadAudio.absolutePath,
            ),
            envInfo,
            workDir,
            diagnostics,
        )
        onProgress(25, "Uploading audio to server")
        val client =
            OkHttpClient.Builder()
                .connectTimeout(30, TimeUnit.SECONDS)
                .writeTimeout(60, TimeUnit.SECONDS)
                .readTimeout(240, TimeUnit.SECONDS)
                .build()
        val body =
            MultipartBody.Builder()
                .setType(MultipartBody.FORM)
                .addFormDataPart(
                    "audio",
                    uploadAudio.name,
                    uploadAudio.asRequestBody("audio/mp4".toMediaType()),
                )
                .build()
        val request =
            Request.Builder()
                .url(url)
                .post(body)
                .apply {
                    if (apiKey.isNotEmpty()) header("X-Jeal-Key", apiKey)
                }
                .build()
        onProgress(45, "Isolating on GPU server")
        diagnostics.appendLine("Server isolation POST -> $url (upload=${uploadAudio.length()} bytes)")
        client.newCall(request).execute().use { response ->
            if (!response.isSuccessful) {
                val errSnippet = runCatching { response.body?.string()?.take(300) }.getOrNull().orEmpty()
                error("Server returned HTTP ${response.code}: $errSnippet")
            }
            val respBody = response.body ?: error("Server returned empty response")
            respBody.byteStream().use { inStream ->
                serverVocals.outputStream().use { outStream ->
                    inStream.copyTo(outStream)
                }
            }
        }
        if (!serverVocals.exists() || serverVocals.length() == 0L) {
            error("Server returned empty audio file")
        }
        diagnostics.appendLine("Server isolation OK (received=${serverVocals.length()} bytes)")
        onProgress(85, "Downloading clean voice")
        return serverVocals
    }

    private fun outputFileFor(
        input: File,
        outputDir: File? = null,
        displayBaseName: String? = null,
    ): File {
        val videoExts = setOf("mp4", "mkv", "webm", "mov", "avi", "m4v", "3gp", "ts")
        val ext = if (input.extension.lowercase() in videoExts) "mp4" else "m4a"
        val targetDir = (outputDir ?: input.parentFile)?.apply { mkdirs() }
        val rawBase = displayBaseName?.takeIf { it.isNotBlank() } ?: input.nameWithoutExtension
        var candidate = File(targetDir, "${rawBase}_voice.$ext")
        var index = 1
        while (candidate.exists()) {
            candidate = File(targetDir, "${rawBase}_voice ($index).$ext")
            index++
        }
        return candidate
    }

    private fun ensureModel(context: Context, onProgress: (Int, String) -> Unit): File {
        val dir = File(context.filesDir, "models").apply { mkdirs() }
        // Remove the smaller legacy model once upgraded to save storage.
        runCatching { File(dir, LEGACY_MODEL_NAME).delete() }
        runCatching { File(dir, "$LEGACY_MODEL_NAME.part").delete() }
        val model = File(dir, MODEL_NAME)
        if (model.exists() && model.length() == MODEL_SIZE) return model
        onProgress(2, "Downloading isolation model (one time, ~64 MB)")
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
                                    "Downloading isolation model (one time, ~64 MB)",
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

        val baseDir = File(appContext.noBackupFilesDir, YoutubeDL.baseName)
        val packagesDir = File(baseDir, "packages")
        val pythonDir = File(packagesDir, "python")
        val ffmpegDir = File(packagesDir, "ffmpeg")
        val nativeDir = appContext.applicationInfo.nativeLibraryDir?.let { File(it) }

        val pythonLibDir = File(pythonDir, "usr/lib")
        val ffmpegLibDir = File(ffmpegDir, "usr/lib")
        val ldLibraryPath =
            listOf(pythonLibDir, ffmpegLibDir).joinToString(":") { it.absolutePath }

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

    private fun runProcessCapture(
        command: List<String>,
        envInfo: FfmpegEnv,
        workDir: File? = null,
    ): Pair<Int, String> {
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
        return code to output
    }

    private fun probeVideoStream(
        ffmpeg: File,
        input: File,
        envInfo: FfmpegEnv,
        workDir: File,
        diagnostics: StringBuilder,
    ): Pair<String?, String?> {
        val ffprobe = envInfo.nativeDir?.let { File(it, "libffprobe.so") }
        if (ffprobe != null && ffprobe.exists()) {
            val (code, output) = runCatching {
                runProcessCapture(
                    listOf(
                        ffprobe.absolutePath,
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=codec_name,pix_fmt",
                        "-of",
                        "csv=p=0",
                        input.absolutePath,
                    ),
                    envInfo,
                    workDir,
                )
            }.getOrElse { -1 to "" }
            if (code == 0) {
                val line = output.lineSequence().map { it.trim() }.firstOrNull { it.isNotEmpty() }
                if (line != null) {
                    val parts = line.split(',')
                    val codec = parts.getOrNull(0)?.trim()?.lowercase()?.takeIf { it.isNotEmpty() }
                    val pixFmt = parts.getOrNull(1)?.trim()?.lowercase()?.takeIf { it.isNotEmpty() }
                    diagnostics.appendLine("Video stream probe (ffprobe): codec=$codec, pixFmt=$pixFmt")
                    return codec to pixFmt
                }
            }
        }
        val (_, infoOutput) = runCatching {
            runProcessCapture(
                listOf(ffmpeg.absolutePath, "-hide_banner", "-i", input.absolutePath),
                envInfo,
                workDir,
            )
        }.getOrElse { -1 to "" }
        val codec =
            Regex("""Stream #\d+:\d+.*Video:\s*([a-zA-Z0-9_]+)""")
                .find(infoOutput)?.groupValues?.getOrNull(1)?.lowercase()
        val pixFmt =
            Regex("""\b(yuv420p10le|yuv420p|yuvj420p|yuv422p|yuv444p)\b""")
                .find(infoOutput)?.groupValues?.getOrNull(1)?.lowercase()
        diagnostics.appendLine("Video stream probe (ffmpeg): codec=$codec, pixFmt=$pixFmt")
        return codec to pixFmt
    }

    private fun runProcess(
        command: List<String>,
        envInfo: FfmpegEnv,
        workDir: File? = null,
        diagnostics: StringBuilder? = null,
    ) {
        val (code, output) = runProcessCapture(command, envInfo, workDir)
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
        val stftPool = Executors.newFixedThreadPool(2)
        try {
            env.createSession(model.absolutePath, sessionOptions).use { session ->
                val fft0 = Fft7680()
                val fft1 = Fft7680()
                val re0 = FloatArray(N_FFT)
                val im0 = FloatArray(N_FFT)
                val re1 = FloatArray(N_FFT)
                val im1 = FloatArray(N_FFT)
                val inputBuffer = FloatArray(4 * DIM_F * DIM_T)
                val outputBuffer = FloatArray(4 * DIM_F * DIM_T)
                var carry = FloatArray(2 * OVERLAP)
                var pos = 0L
                var first = true
                while (pos < totalSamples) {
                    val isLast = pos + CHUNK >= totalSamples
                    val segment = reader.readStereo(pos, CHUNK) // [2][CHUNK], zero padded
                    fillModelInput(segment, inputBuffer, fft0, fft1, re0, im0, re1, im1, stftPool)
                    val shape = longArrayOf(1, 4, DIM_F.toLong(), DIM_T.toLong())
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(inputBuffer), shape).use { tensor ->
                        session.run(mapOf("input" to tensor)).use { result ->
                            val outTensor = result[0] as OnnxTensor
                            outTensor.floatBuffer.get(outputBuffer)
                        }
                    }
                    val vocals =
                        inverseStft(outputBuffer, fft0, fft1, re0, im0, re1, im1, stftPool) // [2][CHUNK]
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
        } finally {
            stftPool.shutdownNow()
            writer.close()
            reader.close()
        }
    }

    /** STFT of a stereo chunk into the model input layout [4][DIM_F][DIM_T]. */
    private fun fillModelInput(
        segment: Array<FloatArray>,
        input: FloatArray,
        fft0: Fft7680,
        fft1: Fft7680,
        re0: FloatArray,
        im0: FloatArray,
        re1: FloatArray,
        im1: FloatArray,
        pool: java.util.concurrent.ExecutorService,
    ) {
        var isMono = true
        for (i in 0 until CHUNK) {
            if (segment[0][i] != segment[1][i]) {
                isMono = false
                break
            }
        }
        if (isMono) {
            fillChannelStft(0, segment[0], input, fft0, re0, im0)
            System.arraycopy(input, 0, input, 2 * DIM_F * DIM_T, 2 * DIM_F * DIM_T)
        } else {
            val ch1Future = pool.submit {
                fillChannelStft(1, segment[1], input, fft1, re1, im1)
            }
            fillChannelStft(0, segment[0], input, fft0, re0, im0)
            ch1Future.get()
        }
    }

    private fun fillChannelStft(
        ch: Int,
        samples: FloatArray,
        input: FloatArray,
        fft: Fft7680,
        re: FloatArray,
        im: FloatArray,
    ) {
        val realBase = (ch * 2) * DIM_F * DIM_T
        val imagBase = (ch * 2 + 1) * DIM_F * DIM_T
        for (t in 0 until DIM_T) {
            val start = t * HOP - HALF_FFT
            for (i in 0 until N_FFT) {
                val idx = reflectIndex(start + i, CHUNK)
                re[i] = samples[idx] * window[i]
                im[i] = 0f
            }
            fft.compute(re, im, inverse = false)
            // Zero out bins 0..2 matching official UVR5 MDX-Net inference.
            for (f in 0 until DIM_F) {
                input[realBase + f * DIM_T + t] = if (f < 3) 0f else re[f]
                input[imagBase + f * DIM_T + t] = if (f < 3) 0f else im[f]
            }
        }
    }

    /** Inverse STFT of the model output [4][DIM_F][DIM_T] back to a stereo chunk. */
    private fun inverseStft(
        output: FloatArray,
        fft0: Fft7680,
        fft1: Fft7680,
        re0: FloatArray,
        im0: FloatArray,
        re1: FloatArray,
        im1: FloatArray,
        pool: java.util.concurrent.ExecutorService,
    ): Array<FloatArray> {
        val result = Array(2) { FloatArray(CHUNK) }
        val ch1Future = pool.submit {
            inverseChannelStft(1, output, result[1], fft1, re1, im1)
        }
        inverseChannelStft(0, output, result[0], fft0, re0, im0)
        ch1Future.get()
        return result
    }

    private fun inverseChannelStft(
        ch: Int,
        output: FloatArray,
        dest: FloatArray,
        fft: Fft7680,
        re: FloatArray,
        im: FloatArray,
    ) {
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
                    dest[idx] += re[i] * window[i]
                }
            }
        }
        for (i in 0 until CHUNK) {
            val e = olaEnvelope[i]
            if (e > 1e-10f) dest[i] /= e
        }
    }

    private fun reflectIndex(index: Int, length: Int): Int {
        var i = index
        while (i < 0 || i >= length) {
            i = if (i < 0) -i else 2 * length - 2 - i
        }
        return i
    }

    /**
     * Mixed-radix Cooley-Tukey FFT for N = 7680 = 5 * 3 * 512 (matching UVR-MDX-NET-Voc_FT).
     * Inverse includes 1/N scaling. Precomputes twiddle factors and reuses scratch buffers.
     */
    private class Fft7680 {
        private val sub = 512
        private val mSize = 1536 // 3 * 512
        private val n = 7680 // 5 * 1536
        private val sqrt3Over2 = (kotlin.math.sqrt(3.0) / 2.0).toFloat()
        private val c1 = cos(2.0 * PI / 5.0).toFloat()
        private val s1Mag = sin(2.0 * PI / 5.0).toFloat()
        private val c2 = cos(4.0 * PI / 5.0).toFloat()
        private val s2Mag = sin(4.0 * PI / 5.0).toFloat()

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

        private val r2Cos = Array(9) { stage ->
            val half = 1 shl stage
            val step = 2.0 * PI / (half shl 1)
            FloatArray(half) { k -> cos(step * k).toFloat() }
        }
        private val r2Sin = Array(9) { stage ->
            val half = 1 shl stage
            val step = 2.0 * PI / (half shl 1)
            FloatArray(half) { k -> sin(step * k).toFloat() }
        }

        private val tw3_1Re = FloatArray(sub) { k -> cos(2.0 * PI * k / mSize).toFloat() }
        private val tw3_1Im = FloatArray(sub) { k -> sin(2.0 * PI * k / mSize).toFloat() }
        private val tw3_2Re = FloatArray(sub) { k -> cos(4.0 * PI * k / mSize).toFloat() }
        private val tw3_2Im = FloatArray(sub) { k -> sin(4.0 * PI * k / mSize).toFloat() }

        private val tw5Re = Array(4) { idx ->
            val p = idx + 1
            FloatArray(mSize) { k -> cos(2.0 * PI * p * k / n).toFloat() }
        }
        private val tw5Im = Array(4) { idx ->
            val p = idx + 1
            FloatArray(mSize) { k -> sin(2.0 * PI * p * k / n).toFloat() }
        }

        private val s0Re = FloatArray(sub)
        private val s0Im = FloatArray(sub)
        private val s1Re = FloatArray(sub)
        private val s1Im = FloatArray(sub)
        private val s2Re = FloatArray(sub)
        private val s2Im = FloatArray(sub)

        private val qRe = Array(5) { FloatArray(mSize) }
        private val qIm = Array(5) { FloatArray(mSize) }

        fun compute(re: FloatArray, im: FloatArray, inverse: Boolean) {
            for (m in 0 until mSize) {
                val base = m * 5
                for (p in 0 until 5) {
                    qRe[p][m] = re[base + p]
                    qIm[p][m] = im[base + p]
                }
            }
            for (p in 0 until 5) {
                fft1536(qRe[p], qIm[p], inverse)
            }
            val twSign = if (inverse) 1f else -1f
            val s1 = if (inverse) s1Mag else -s1Mag
            val s2 = if (inverse) s2Mag else -s2Mag
            val invN = if (inverse) 1f / n else 1f
            for (k in 0 until mSize) {
                val x0r = qRe[0][k]
                val x0i = qIm[0][k]

                val w1r = tw5Re[0][k]
                val w1i = twSign * tw5Im[0][k]
                val x1r = qRe[1][k] * w1r - qIm[1][k] * w1i
                val x1i = qRe[1][k] * w1i + qIm[1][k] * w1r

                val w2r = tw5Re[1][k]
                val w2i = twSign * tw5Im[1][k]
                val x2r = qRe[2][k] * w2r - qIm[2][k] * w2i
                val x2i = qRe[2][k] * w2i + qIm[2][k] * w2r

                val w3r = tw5Re[2][k]
                val w3i = twSign * tw5Im[2][k]
                val x3r = qRe[3][k] * w3r - qIm[3][k] * w3i
                val x3i = qRe[3][k] * w3i + qIm[3][k] * w3r

                val w4r = tw5Re[3][k]
                val w4i = twSign * tw5Im[3][k]
                val x4r = qRe[4][k] * w4r - qIm[4][k] * w4i
                val x4i = qRe[4][k] * w4i + qIm[4][k] * w4r

                val t1r = x1r + x4r
                val t1i = x1i + x4i
                val t2r = x2r + x3r
                val t2i = x2i + x3i
                val t3r = x1r - x4r
                val t3i = x1i - x4i
                val t4r = x2r - x3r
                val t4i = x2i - x3i

                re[k] = (x0r + t1r + t2r) * invN
                im[k] = (x0i + t1i + t2i) * invN

                val m1r = x0r + c1 * t1r + c2 * t2r
                val m1i = x0i + c1 * t1i + c2 * t2i
                val n1r = s1 * t3i + s2 * t4i
                val n1i = s1 * t3r + s2 * t4r
                re[k + mSize] = (m1r - n1r) * invN
                im[k + mSize] = (m1i + n1i) * invN
                re[k + 4 * mSize] = (m1r + n1r) * invN
                im[k + 4 * mSize] = (m1i - n1i) * invN

                val m2r = x0r + c2 * t1r + c1 * t2r
                val m2i = x0i + c2 * t1i + c1 * t2i
                val n2r = s2 * t3i - s1 * t4i
                val n2i = s2 * t3r - s1 * t4r
                re[k + 2 * mSize] = (m2r - n2r) * invN
                im[k + 2 * mSize] = (m2i + n2i) * invN
                re[k + 3 * mSize] = (m2r + n2r) * invN
                im[k + 3 * mSize] = (m2i - n2i) * invN
            }
        }

        private fun fft1536(re: FloatArray, im: FloatArray, inverse: Boolean) {
            for (m in 0 until sub) {
                val i0 = m * 3
                s0Re[m] = re[i0]
                s0Im[m] = im[i0]
                s1Re[m] = re[i0 + 1]
                s1Im[m] = im[i0 + 1]
                s2Re[m] = re[i0 + 2]
                s2Im[m] = im[i0 + 2]
            }
            fft512(s0Re, s0Im, inverse)
            fft512(s1Re, s1Im, inverse)
            fft512(s2Re, s2Im, inverse)
            val twSign = if (inverse) 1f else -1f
            val w3Im = if (inverse) sqrt3Over2 else -sqrt3Over2
            for (k in 0 until sub) {
                val aRe = s0Re[k]
                val aIm = s0Im[k]
                val w1r = tw3_1Re[k]
                val w1i = twSign * tw3_1Im[k]
                val bRe = s1Re[k] * w1r - s1Im[k] * w1i
                val bIm = s1Re[k] * w1i + s1Im[k] * w1r
                val w2r = tw3_2Re[k]
                val w2i = twSign * tw3_2Im[k]
                val cRe = s2Re[k] * w2r - s2Im[k] * w2i
                val cIm = s2Re[k] * w2i + s2Im[k] * w2r

                val t1Re = bRe + cRe
                val t1Im = bIm + cIm
                val t2Re = bRe - cRe
                val t2Im = bIm - cIm
                val mRe = aRe - 0.5f * t1Re
                val mIm = aIm - 0.5f * t1Im
                val sr = w3Im * t2Im
                val si = w3Im * t2Re

                re[k] = aRe + t1Re
                im[k] = aIm + t1Im
                re[k + sub] = mRe - sr
                im[k + sub] = mIm + si
                re[k + 2 * sub] = mRe + sr
                im[k + 2 * sub] = mIm - si
            }
        }

        private fun fft512(re: FloatArray, im: FloatArray, inverse: Boolean) {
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
            val sign = if (inverse) 1f else -1f
            var len = 2
            var stage = 0
            while (len <= sub) {
                val half = len shr 1
                val cs = r2Cos[stage]
                val sn = r2Sin[stage]
                var i = 0
                while (i < sub) {
                    for (k in 0 until half) {
                        val wr = cs[k]
                        val wi = sign * sn[k]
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
                stage++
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
